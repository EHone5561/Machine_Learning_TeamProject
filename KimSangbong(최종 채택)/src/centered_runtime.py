"""Trajectory-only centered Sim model using the established named-channel parser."""
import numpy as np
from scipy.special import expit, logit

from mixed_demo.telemetry import read_csv
from telemetry import Episode, features, active_arm, interpolate, REFLECTION, JOINTS

HAND_ORDER = [0,1,3,2]  # frozen parser: index, middle, pinky, ring


def centered_features(tape):
    e=Episode("",1,0,tape.t,tape.q,tape.u,tape.hand[:,:,HAND_ORDER],tape.hand_u[:,:,HAND_ORDER])
    return features(e,complete=False)[0]


def coordination_features(tape):
    """Exactly the 21 candidate correlations, with the original centered chart and epsilon."""
    side = active_arm(tape.q)
    q = tape.q[:, side] * (REFLECTION if side else np.ones(7))
    normalized = interpolate(tape.t, q, np.linspace(0, tape.t[-1], 64))
    anchored = normalized - normalized[0]
    dq = np.diff(anchored, axis=0)
    x = dq - dq.mean(axis=0)
    g = x.T @ x
    scale = np.sqrt(np.diag(g))
    g /= np.maximum(scale[:, None] * scale[None, :], 1e-15)
    i, j = np.triu_indices(7, k=1)
    return {f"coord|{JOINTS[a]}_{JOINTS[b]}": float(g[a,b]) for a,b in zip(i,j)}


def feature_contributions(tape, model):
    """Additive log-odds contributions; not causal importances."""
    case = coordination_features(tape) if len(model['columns']) == 10 else centered_features(tape)
    x = np.array([case[name] for name in model['columns']])
    z = (x - np.asarray(model['mean'])) / np.asarray(model['scale'])
    w = np.asarray(model['coefficient'])
    return x, z, w, z*w


def sim_probability(path, model):
    case = coordination_features(read_csv(path)) if len(model['columns']) == 10 else centered_features(read_csv(path))
    x=np.array([case[name] for name in model["columns"]])
    z=(x-np.asarray(model["mean"]))/np.asarray(model["scale"])
    raw=float(z@model["coefficient"]+model["intercept"])
    # FINAL CHANGE: balanced checkpoint uses the raw head, no prior adjustment.
    p = float(expit(raw))
    if model.get("class_weight") == "balanced":
        return p, p
    return p, float(expit(raw-logit(model["source_prior"])))


def replace_sim(base, paths, model):
    result=base.copy()
    result["decision_score"]=base.p_success
    result["sim_probability_source_prior"]=base.p_success_sim_expert
    for i,path in enumerate(paths):
        g=base.at[i,"p_sim"]
        if g<.5:
            continue
        p,s=sim_probability(path,model)
        old=base.at[i,"p_success_sim_expert"]
        result.at[i,"sim_probability_source_prior"]=p
        result.at[i,"p_success_sim_expert"]=p
        result.at[i,"p_success"]=base.at[i,"p_success"]+.5*g*(p-old)
        result.at[i,"decision_score"]=base.at[i,"p_success"]+.5*g*(s-old)
        result.at[i,"method"]="guarded_coordination10_sim" if len(model["columns"]) == 10 else "guarded_centered_sim"
    if not result.decision_score.between(0,1).all():
        raise ValueError("Centered expert produced an invalid decision score")
    result["prediction"]=np.where(result.decision_score>=.5,"success","fail")
    return result
