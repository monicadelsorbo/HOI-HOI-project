"""Valutazione di HaMeR su DexYCB (Parte 2): metriche della Tabella 1 su un DataLoader."""
import json
import os
import time

import numpy as np
import torch

from models.hamer_adapter import hamer_to_camera
from utils.metrics import HandMetrics


@torch.no_grad()
def evaluate_hamer(model, loader, mano_gt, device, max_batches=None, run=None, prefix="test", out_file=None,
                   method="lstsq"):
    """Valuta HaMeR su loader e restituisce le metriche della Tabella 1.

    Args:
        model: HaMeR (forward con {"img": (B, 3, 256, 256)}).
        loader: DataLoader di DexYCBSubset, senza augmentation.
        mano_gt: utils.mano_gt.ManoGT, per vertici e joint veri.
        device (str): "cuda" o "cpu".
        max_batches (int): se indicato, si ferma dopo questi batch (per i test).
        run: run di W&B; None = nessun log.
        prefix (str): prefisso delle chiavi su W&B (es. "test", "val").
        out_file (str): .json dei risultati; accanto si salva un .npz con gli errori per campione.
        method (str): traslazione nella camera vera, "lstsq" (default) o "anchor" (vedi models/hamer_adapter.py).

    Returns:
        dict: {"all": metriche, "right": solo destre, "left": solo sinistre} (mm; AUC in [0, 1]).
    """
    model.eval()
    m = HandMetrics()
    ids = {"scene": [], "serial": [], "frame": []}                    # per ritrovare ogni campione
    n_tot = len(loader) if max_batches is None else min(max_batches, len(loader))
    t0 = time.perf_counter()
    for b, batch in enumerate(loader):
        if b == n_tot:
            break
        out = model({"img": batch["img"].to(device)})
        pj, pv, _ = hamer_to_camera(out, batch["crop_affine"].to(device), batch["K"].to(device), method=method) # predizione
        gv, gj = mano_gt(batch)                                                                   # verita'
        m.update(pj, gj, pv, gv, batch["is_right"].numpy())
        for k in ids:
            v = batch["meta"][k]
            ids[k] += v.tolist() if torch.is_tensor(v) else list(v)
        if (b + 1) % 20 == 0 or b + 1 == n_tot:
            print(f"batch {b + 1}/{n_tot} | {time.perf_counter() - t0:.0f} s", flush=True)

    res = {"all": m.summary()}
    for side in ("right", "left"):                                    # solo i lati presenti
        r = m.summary(side)
        if r["n"] > 0:
            res[side] = r
    if run is not None:
        for part, r in res.items():
            run.summary.update({f"{prefix}{'' if part == 'all' else '_' + part}/{k}": v for k, v in r.items()})
    if out_file is not None:
        os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
        with open(out_file, "w") as f:
            json.dump(res, f, indent=2)
        np.savez_compressed(out_file.replace(".json", "_per_campione.npz"),
                            is_right=np.concatenate(m.is_right),
                            **{k: np.asarray(v) for k, v in ids.items()},
                            **{f"err_{k}": np.concatenate(v).mean(1) for k, v in m.err.items()})  # mm, media per campione
    return res