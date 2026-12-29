"""Metriche della mano (Tabella 1 e 2): ..."""
import numpy as np
import torch
"""Metriche della mano (Tabella 1 e 2): MPJPE, RRJ, PAJ, AUCJ sui 21 joint e MPVPE, RRV, PAV, AUCV sui 778 vertici.

Tutti gli ingressi sono in metri nello stesso sistema (camera); le metriche escono in mm.
RR = root-relative (si sottrae il polso, joint 0). PA = dopo l'allineamento di Procrustes (Umeyama, TPAMI 1991).
AUC = area sotto la curva PCK per soglie 0-50 mm, normalizzata in [0, 1], calcolata sull'errore assoluto.
"""
import numpy as np
import torch

AUC_THRESH_MM = np.linspace(0.0, 50.0, 51)        # soglie della curva PCK, 1 mm di passo


def procrustes_align(pred, gt):
    """Allinea pred a gt con la similarita' ottima s, R, t (per campione).

    Args:
        pred, gt (torch.Tensor): (B, N, 3).
    Returns:
        torch.Tensor: (B, N, 3) = s * R pred + t, con (s, R, t) che minimizza la distanza quadratica da gt.
    """
    pred, gt = pred.double(), gt.double()                       # SVD stabile
    mu_p, mu_g = pred.mean(1, keepdim=True), gt.mean(1, keepdim=True)
    X, Y = pred - mu_p, gt - mu_g                               # punti centrati
    H = X.transpose(1, 2) @ Y                                   # (B, 3, 3) covarianza incrociata
    U, S, Vt = torch.linalg.svd(H)
    V = Vt.transpose(1, 2)
    d = torch.sign(torch.linalg.det(V @ U.transpose(1, 2)))      # -1 se la soluzione sarebbe una riflessione
    D = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], dim=-1))
    R = V @ D @ U.transpose(1, 2)                               # rotazione ottima
    s = (S * D.diagonal(dim1=1, dim2=2)).sum(-1) / (X ** 2).sum(dim=(1, 2))   # scala ottima
    return s[:, None, None] * X @ R.transpose(1, 2) + mu_g


def pck_auc(err_mm):
    """AUC della PCK: err_mm = errori per punto (qualsiasi forma), in mm."""
    e = np.asarray(err_mm).ravel()
    pck = [(e <= t).mean() for t in AUC_THRESH_MM]
    trapezoid = getattr(np, "trapezoid", None) or np.trapz      # NumPy >= 2.0: trapezoid; versioni vecchie: trapz
    return float(trapezoid(pck, AUC_THRESH_MM) / AUC_THRESH_MM[-1])


class HandMetrics:
    """Accumula gli errori per punto batch dopo batch e alla fine calcola le metriche."""

    KEYS = ("J", "RRJ", "PAJ", "V", "RRV", "PAV")

    def __init__(self):
        self.err = {k: [] for k in self.KEYS}                    # liste di array (B, N) in mm
        self.is_right = []

    @torch.no_grad()
    def update(self, pred_j, gt_j, pred_v, gt_v, is_right=None):
        """pred_j, gt_j: (B, 21, 3); pred_v, gt_v: (B, 778, 3); metri, stesso sistema di riferimento."""
        pred_j, gt_j, pred_v, gt_v = (x.detach().double().cpu() for x in (pred_j, gt_j, pred_v, gt_v))
        dist = lambda a, b: (1000.0 * (a - b).norm(dim=-1)).numpy()       # (B, N) in mm
        rp, rg = pred_j[:, :1], gt_j[:, :1]                               # polsi (B, 1, 3)
        self.err["J"].append(dist(pred_j, gt_j))
        self.err["RRJ"].append(dist(pred_j - rp, gt_j - rg))
        self.err["PAJ"].append(dist(procrustes_align(pred_j, gt_j), gt_j))
        self.err["V"].append(dist(pred_v, gt_v))
        self.err["RRV"].append(dist(pred_v - rp, gt_v - rg))              # vertici relativi al polso della propria mano
        self.err["PAV"].append(dist(procrustes_align(pred_v, gt_v), gt_v))
        if is_right is not None:
            self.is_right.append(np.asarray(is_right, dtype=bool).reshape(-1))

    def summary(self, side=None):
        """Metriche in mm (AUC in [0, 1]). side = None (tutti), "right" o "left" (lato ORIGINALE)."""
        e = {k: np.concatenate(v) for k, v in self.err.items()}
        if side is not None:
            m = np.concatenate(self.is_right) == (side == "right")
            e = {k: v[m] for k, v in e.items()}
        if len(e["J"]) == 0:                                    # nessun campione di questo lato
            return {"n": 0}
        out = {"MPVPE": e["V"].mean(), "RRV": e["RRV"].mean(), "PAV": e["PAV"].mean(), "AUCV": pck_auc(e["V"]),
               "MPJPE": e["J"].mean(), "RRJ": e["RRJ"].mean(), "PAJ": e["PAJ"].mean(), "AUCJ": pck_auc(e["J"]),
               # AUC su RR e PA: solo per confronto, finche' la TA non conferma la definizione
               "AUCJ_RR": pck_auc(e["RRJ"]), "AUCJ_PA": pck_auc(e["PAJ"]),
               "AUCV_RR": pck_auc(e["RRV"]), "AUCV_PA": pck_auc(e["PAV"]),
               "n": len(e["J"])}
        return {k: float(v) for k, v in out.items()}