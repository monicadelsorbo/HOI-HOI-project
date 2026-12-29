"""Uscite di HaMeR -> joint e vertici 3D nella camera vera del campione, in metri.

HaMeR stima la mano senza traslazione (origine del modello MANO), i 21 joint 2D nel crop e una camera
"finta" del crop (pred_cam = (s, tx, ty), focale EXTRA.FOCAL_LENGTH). La traslazione T nella camera vera
del crop, K_crop = C K, si calcola in due modi:
- "lstsq" (default): T che proietta i 21 joint 3D di HaMeR nei suoi 21 joint 2D con la camera vera,
  ai minimi quadrati (come estimate_translation di SPIN, Kolotouros et al. 2019);
- "anchor": T dalla camera finta, imponendo che l'origine del modello cada nello stesso pixel:
  Tz = 2 fx / (S s),  Tx = tx + (S/2 - cx) Tz / fx,  Ty = ty + (S/2 - cy) Tz / fy.
Sulla validation (8 campioni) lstsq: MPJPE 13,3 mm contro 32,2 mm di anchor; RRJ e PAJ invariati.
Il risultato e' nello stesso sistema delle label (specchiato per le sinistre con flip). Le 5 punte delle
dita si ricalcolano dai vertici con gli indici di manopth, come le label di DexYCB.
"""
import torch

MANOPTH_TIPS = [745, 317, 444, 556, 673]     # vertici delle punte: pollice, indice, medio, anulare, mignolo (mano destra)
TIP_POS = [4, 8, 12, 16, 20]                 # posizioni delle punte nei 21 joint (stesso ordine in HaMeR e DexYCB)


def crop_camera(crop_affine, K):
    """C (B, 2, 3) e K (B, 3, 3) -> K_crop (B, 3, 3): camera virtuale del crop."""
    B = K.shape[0]
    last = torch.tensor([0.0, 0.0, 1.0], dtype=K.dtype, device=K.device).expand(B, 1, 3)
    return torch.cat([crop_affine.to(K), last], dim=1) @ K


def fit_translation(J, uv, Kc):
    """Traslazione T (B, 3) che proietta i punti J (B, N, 3) nei pixel uv (B, N, 2) con la camera Kc (B, 3, 3).

    Minimi quadrati lineari su 2N equazioni (come estimate_translation di SPIN, Kolotouros et al. 2019):
        fx Tx - (u - cx) Tz = (u - cx) Z - fx X,     fy Ty - (v - cy) Tz = (v - cy) Z - fy Y
    """
    J, uv, Kc = J.double(), uv.double(), Kc.double()
    fx, fy = Kc[:, 0, 0, None], Kc[:, 1, 1, None]                  # (B, 1)
    du, dv = uv[..., 0] - Kc[:, 0, 2, None], uv[..., 1] - Kc[:, 1, 2, None]   # (B, N) pixel meno centro
    X, Y, Z = J.unbind(-1)
    zero = torch.zeros_like(du)
    A = torch.cat([torch.stack([fx.expand_as(du), zero, -du], -1),           # righe per u
                   torch.stack([zero, fy.expand_as(dv), -dv], -1)], dim=1)   # righe per v -> (B, 2N, 3)
    b = torch.cat([du * Z - fx * X, dv * Z - fy * Y], dim=1)                  # (B, 2N)
    return torch.linalg.lstsq(A, b[..., None]).solution[..., 0].float()       # (B, 3)


def hamer_to_camera(out, crop_affine, K, img_size=256, method="lstsq"):
    """Forward di HaMeR -> (joint (B, 21, 3), vertici (B, 778, 3), traslazione T (B, 3)) in metri, camera vera.

    method="lstsq": T dai 21 joint 2D di HaMeR con la camera vera (minimi quadrati);
    method="anchor": T dalla camera del crop di HaMeR, ancorata all'origine del modello MANO.
    """
    verts = out["pred_vertices"]
    Kc = crop_camera(crop_affine, K.to(verts))
    if method == "lstsq":
        uv = (out["pred_keypoints_2d"] + 0.5) * img_size              # 2D di HaMeR in pixel del crop
        T = fit_translation(out["pred_keypoints_3d"], uv, Kc)         # joint con le punte di HaMeR: corrispondono ai suoi 2D
    else:
        fx, fy, cx, cy = Kc[:, 0, 0], Kc[:, 1, 1], Kc[:, 0, 2], Kc[:, 1, 2]
        s, tx, ty = out["pred_cam"].unbind(-1)
        tz = 2.0 * fx / (img_size * s + 1e-9)
        T = torch.stack([tx + (img_size / 2 - cx) * tz / fx, ty + (img_size / 2 - cy) * tz / fy, tz], dim=-1)
    joints = out["pred_keypoints_3d"].clone()
    joints[:, TIP_POS] = verts[:, MANOPTH_TIPS]                       # punte come le label (manopth), dopo il calcolo di T
    return joints + T[:, None], verts + T[:, None], T