"""A reimplementation of PACE (Qu et al., arXiv:2609.22031) from the paper's description.

This is NOT the authors' code, which is not public. It follows the two stages
the paper describes. Where the paper is silent we made a choice, listed here,
and experiment R1 must show how close the result is to their table:

  A1  the dimension of the accent subspace is not stated      -> `dim`, default 16
  A2  the scale of the transport cost is not stated           -> cost divided by its median
  A3  the stabiliser of the bank average is not stated        -> 1e-8
  A4  frames are edited whether speech or silence, as the paper describes no alignment

Stage 1: frames are moved inside a subspace that predicts accent (PLS against
accent labels), towards a transport-weighted average of target-accent frames.
Stage 2: the result is fused with the mean of its nearest target-accent frames.
"""
import numpy as np


def fit_subspace(X, accents, dim=16):
    """Accent-predictive subspace. X (N, d) frames, accents (N,) labels.

    Returns (mean, std, P) with P (dim, d) orthonormal rows, for standardised frames.
    """
    from sklearn.cross_decomposition import PLSRegression
    mean, std = X.mean(0), X.std(0) + 1e-8
    names = np.unique(accents)
    onehot = (accents[:, None] == names[None, :]).astype(float)
    pls = PLSRegression(n_components=dim, scale=False).fit((X - mean) / std, onehot)
    P = np.linalg.qr(pls.x_weights_)[0].T                    # orthonormalise the directions
    return mean, std, P.astype(np.float32)


def stage1_shift(X, bank, subspace, eps=0.01, relax=0.1):
    """The stage-1 displacement of every frame of X, in standardised units, before scaling by alpha.

    Unbalanced entropic transport between the utterance and the bank inside the
    subspace; each frame moves, within the subspace, towards its
    transport-weighted average of bank frames.
    """
    import ot
    mean, std, P = subspace
    H, B = (X - mean) / std, (bank - mean) / std
    Zs, Zb = H @ P.T, B @ P.T
    M = ot.dist(Zs.astype(np.float64), Zb.astype(np.float64))
    M /= np.median(M)
    a, b = np.full(len(Zs), 1 / len(Zs)), np.full(len(Zb), 1 / len(Zb))
    plan = ot.unbalanced.sinkhorn_unbalanced(a, b, M, reg=eps, reg_m=relax, method="sinkhorn_stabilized")
    h_bar = (plan @ B) / (plan.sum(1, keepdims=True) + 1e-8)
    return ((h_bar @ P.T - Zs) @ P).astype(np.float32)


def edit(X, bank, subspace, alpha=1.0, gamma=0.7, k=4, shift=None):
    """PACE on the frames X (T, d) of one utterance, with `bank` (N, d) target-accent frames.

    alpha: strength of the stage-1 shift.  gamma: weight of the retrieved frames in stage 2.
    alpha = gamma = 0 is the identity. `shift` is a precomputed stage1_shift, to avoid solving
    the same transport problem twice.
    """
    mean, std, P = subspace
    H, B = (X - mean) / std, (bank - mean) / std             # standardised frames
    if alpha > 0:                                             # stage 1: shift inside the subspace
        H = H + alpha * (stage1_shift(X, bank, subspace) if shift is None else shift)
    if gamma > 0:                                             # stage 2: retrieval and fusion
        Z, Zb = H @ P.T, B @ P.T
        sim = (Z / np.linalg.norm(Z, axis=1, keepdims=True)) @ (Zb / np.linalg.norm(Zb, axis=1, keepdims=True)).T
        nn = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        H = (1 - gamma) * H + gamma * B[nn].mean(1)
    return (H * std + mean).astype(np.float32)
