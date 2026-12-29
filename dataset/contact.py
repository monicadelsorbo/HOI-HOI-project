"""Contatto mano - oggetto afferrato e oggetto attivo.

Per ogni istante annotato si calcola la distanza esatta con segno di ognuno dei 778 vertici della mesh MANO
dalla superficie dell'oggetto AFFERRATO (meta.yml["ycb_grasp_ind"]), con le pose della camera master
(pose.npz). Le distanze si calcolano una volta sola e si salvano in un .npz; le etichette (contatto,
oggetto attivo) si ricavano dopo con una soglia tau, che si puo' cambiare senza ricalcolare.

File: {nome sequenza: array (F, 778) float32} in mm, distanza esatta (nessun troncamento), negativa se il
vertice e' dentro l'oggetto, NaN se mano o oggetto non annotati.
Una prima versione calcolava le distanze da tutti gli oggetti della scena: l'oggetto in contatto era sempre
l'afferrato (0 eccezioni su 100 sequenze), quindi basta l'oggetto afferrato.

Segno: con la normale nel punto piu' vicino, confermato per i vertici "dentro" con il numero di avvolgimento
generalizzato (Jacobson et al., SIGGRAPH 2013), robusto lontano dalla superficie e ai buchi delle mesh YCB.
"""
import os

import numpy as np
import torch
import trimesh
import yaml
from scipy.spatial.transform import Rotation
from tqdm.auto import tqdm


# ------------------------------------------------------------------------- MANO
def build_mano_layers(mano_dir):
    """Un ManoLayer per lato, con le impostazioni del toolkit DexYCB (PCA a 45 componenti, posa media non piatta)."""
    from manopth.manolayer import ManoLayer
    return {s: ManoLayer(mano_root=mano_dir, side=s, use_pca=True, ncomps=45, flat_hand_mean=False)
            for s in ("right", "left")}


def load_betas(calib_dir, calib_name):
    """Apre mano_<nome>/mano.yml e restituisce i 10 beta come array."""
    with open(os.path.join(calib_dir, f"mano_{calib_name}", "mano.yml")) as f:
        return np.array(yaml.safe_load(f)["betas"], dtype=np.float32)


def mano_vertices(layer, pose_m, betas):
    """pose_m (51,) di DexYCB -> vertici (778, 3) in metri, nel sistema della camera di pose_m."""
    p = torch.from_numpy(pose_m.astype(np.float32))[None]       # (1, 51): dimensione batch davanti
    b = torch.from_numpy(betas)[None]                           # (1, 10)
    with torch.no_grad():
        verts, _ = layer(p[:, :48], b, p[:, 48:51])             # posa PCA (3+45), forma, traslazione
    return verts[0].numpy() / 1000.0                            # manopth restituisce mm


# ---------------------------------------------------------------------- Oggetti
class ObjectMesh:
    """Mesh di un oggetto YCB in coordinate oggetto (metri), per distanze punto-superficie con segno."""

    def __init__(self, path):
        self.mesh = trimesh.load(path, force="mesh", process=False)

        def winding_number(self, q, block=32):
        """Numero di avvolgimento generalizzato dei punti q (N, 3) in coordinate oggetto (Jacobson et al. 2013):
        ~1 dentro, ~0 fuori, robusto ai buchi della mesh. Somma degli angoli solidi dei triangoli
        (Van Oosterom & Strackee 1983) divisa per 4 pi; si calcola a blocchi di punti per limitare la memoria."""
        tri = self.mesh.triangles                                         # (F, 3, 3)
        w = np.empty(len(q))
        for i in range(0, len(q), block):
            r = tri[None] - q[i:i + block, None, None]                    # (n, F, 3, 3): vertici meno il punto
            a, b, c = r[:, :, 0], r[:, :, 1], r[:, :, 2]
            la, lb, lc = (np.linalg.norm(x, axis=-1) for x in (a, b, c))
            num = np.einsum("nfk,nfk->nf", a, np.cross(b, c))            # a . (b x c)
            den = (la * lb * lc + np.einsum("nfk,nfk->nf", a, b) * lc
                   + np.einsum("nfk,nfk->nf", a, c) * lb + np.einsum("nfk,nfk->nf", b, c) * la)
            w[i:i + block] = 2 * np.arctan2(num, den).sum(axis=1) / (4 * np.pi)
        return np.abs(w)                    # abs: vale anche se la mesh ha le facce orientate al contrario

    def distance(self, v):
        """Vertici v (N, 3) in coordinate oggetto -> distanza esatta con segno (N,) in m; negativa se dentro."""
        p, d, tri = trimesh.proximity.closest_point(self.mesh, v)   # punto piu' vicino, distanza, triangolo
        # 1) Segno veloce: normale nel punto piu' vicino (normali dei vertici pesate con le coordinate
        #    baricentriche); per i triangoli degeneri (area 0) si usa la normale del triangolo.
        with np.errstate(divide="ignore", invalid="ignore"):
            bary = trimesh.triangles.points_to_barycentric(self.mesh.triangles[tri], p)
        n = np.einsum("ij,ijk->ik", bary, self.mesh.vertex_normals[self.mesh.faces[tri]])
        bad = ~np.isfinite(n).all(axis=1)
        n[bad] = self.mesh.face_normals[tri[bad]]
        inside = np.einsum("ij,ij->i", v - p, n) < 0
        # 2) Lontano dalla superficie (spigoli, zone concave) la normale puo' sbagliare: chi risulta dentro
        #    si conferma con il numero di avvolgimento (dentro se > 0,5).
        cand = np.flatnonzero(inside)
        if cand.size:
            inside[cand] = self.winding_number(v[cand]) > 0.5
        return np.where(inside, -d, d)


def load_object_meshes(models_dir, ycb_ids):
    """{id YCB: ObjectMesh} per gli oggetti indicati (models_dir = cartella models di YCB)."""
    from dataset.dexycb_dataset import YCB_CLASSES
    return {i: ObjectMesh(os.path.join(models_dir, YCB_CLASSES[i], "textured_simple.obj"))
            for i in sorted(set(ycb_ids))}


# ------------------------------------------------------------------- Distanze
def sequence_vertex_distances(seq_dir, meta, meshes, layers, betas):
    """Distanze (F, 778) float32 in mm dall'oggetto afferrato; NaN se mano o oggetto non annotati."""
    side, g = meta["mano_sides"][0], meta["ycb_grasp_ind"]
    oid = meta["ycb_ids"][g]                                        # id YCB dell'oggetto afferrato
    with np.load(os.path.join(seq_dir, "pose.npz")) as p:
        pose_m, pose_y = p["pose_m"][:, 0], p["pose_y"][:, g]       # (F, 51), (F, 7): quat xyzw + t (m)
    dist = np.full((len(pose_m), 778), np.nan, np.float32)
    for f in np.flatnonzero(~np.all(pose_m == 0, axis=1)):         # pose_m tutto 0 = mano non annotata
        if np.allclose(pose_y[f], [0, 0, 0, 1, 0, 0, 0]):          # oggetto non annotato
            continue
        verts = mano_vertices(layers[side], pose_m[f], betas)
        R = Rotation.from_quat(pose_y[f, :4]).as_matrix()
        v_obj = (verts - pose_y[f, 4:]) @ R                         # R^T (v - t), vertici in righe
        dist[f] = 1000 * meshes[oid].distance(v_obj)
    return dist


def compute_contact_file(dataset_dir, models_dir, mano_dir, calib_dir, out_file, scenes=None, overwrite=False):
    """Distanze mano - oggetto afferrato di tutte le sequenze.

    Se out_file esiste (e overwrite=False) le carica. Altrimenti le calcola: ogni sequenza si salva subito
    in <out_file senza .npz>_parti/<sequenza>.npy, cosi' se Colab si interrompe, rilanciando si riparte
    dalle sequenze mancanti; alla fine tutto si salva in out_file (.npz compresso).
    """
    if os.path.exists(out_file) and not overwrite:
        with np.load(out_file) as z:
            return {k: z[k] for k in z.files}
    if scenes is None:
        scenes = sorted(s for s in os.listdir(dataset_dir)
                        if os.path.isfile(os.path.join(dataset_dir, s, "meta.yml")))
    metas = {}
    for s in scenes:
        with open(os.path.join(dataset_dir, s, "meta.yml")) as f:
            metas[s] = yaml.safe_load(f)
    parts_dir = out_file[:-4] + "_parti"                            # una sequenza per file (ripresa)
    os.makedirs(parts_dir, exist_ok=True)
    meshes = load_object_meshes(models_dir, [m["ycb_ids"][m["ycb_grasp_ind"]] for m in metas.values()])
    layers = build_mano_layers(mano_dir)
    dist = {}
    for s in tqdm(scenes, desc="distanze mano - oggetto afferrato"):
        part = os.path.join(parts_dir, f"{s}.npy")
        if os.path.exists(part) and not overwrite:
            dist[s] = np.load(part)                                 # gia' calcolata prima di un'interruzione
            continue
        betas = load_betas(calib_dir, metas[s]["mano_calib"][0])
        dist[s] = sequence_vertex_distances(os.path.join(dataset_dir, s), metas[s], meshes, layers, betas)
        np.save(part, dist[s])
    np.savez_compressed(out_file, **dist)
    return dist


# -------------------------------------------------------------------- Etichette
def frame_labels(d, tau):
    """Distanze (778,) dall'oggetto afferrato in un istante -> (contatto, vertici entro tau, distanza minima in mm).
    Mano o oggetto non annotati (tutto NaN) -> (False, 0, NaN)."""
    if np.isnan(d).all():
        return False, 0, float("nan")
    n_c = int((d < tau).sum())
    return n_c > 0, n_c, float(np.nanmin(d))