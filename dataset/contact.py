"""Contatto mano-oggetto e oggetto attivo 

Per ogni frame annotato si calcola la distanza con segno di ognuno dei 778 vertici della mesh MANO
dalla superficie di ogni oggetto YCB della scena (pose della camera master, pose.npz). Le distanze si
calcolano una volta sola e si salvano in un .npz; le etichette (contatto, oggetto attivo) si ricavano
dopo con una soglia tau, che si puo' cambiare senza ricalcolare.

File: {nome sequenza: array (F, n_obj, 778) float16} in mm, troncato a +-CAP_MM, negativo se il vertice
e' dentro l'oggetto, NaN se mano o oggetto non annotati. Oggetti nell'ordine di meta.yml["ycb_ids"].
"""
import os

import numpy as np
import torch
import trimesh
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from tqdm.auto import tqdm

CAP_MM = 20.0   # oltre questa distanza il valore esatto non serve: si salva CAP_MM


# ------------------------------------------------------------------------- MANO
def build_mano_layers(mano_dir):
    """Un ManoLayer per lato, con le impostazioni del toolkit DexYCB (PCA a 45 componenti, posa media non piatta)."""
    from manopth.manolayer import ManoLayer   # import qui: serve solo per calcolare le distanze
    return {s: ManoLayer(mano_root=mano_dir, side=s, use_pca=True, ncomps=45, flat_hand_mean=False)
            for s in ("right", "left")}


def load_betas(calib_dir, calib_name):
    """Forma della mano (10 betas) della calibrazione indicata in meta.yml["mano_calib"]."""
    with open(os.path.join(calib_dir, f"mano_{calib_name}", "mano.yml")) as f:
        return np.array(yaml.safe_load(f)["betas"], dtype=np.float32)


def mano_vertices(layer, pose_m, betas):
    """pose_m (51,) di DexYCB -> vertici (778, 3) in metri, nel sistema della camera di pose_m."""
    p = torch.from_numpy(pose_m.astype(np.float32))[None]       # (1, 51)
    b = torch.from_numpy(betas)[None]                           # (1, 10)
    with torch.no_grad():
        verts, _ = layer(p[:, :48], b, p[:, 48:51])             # posa PCA (3+45), forma, traslazione
    return verts[0].numpy() / 1000.0                            # manopth restituisce mm


# ---------------------------------------------------------------------- Oggetti
class ObjectMesh:
    """Mesh di un oggetto YCB per distanze punto-superficie, in coordinate oggetto (metri)."""

    def __init__(self, path, n_samples=50_000, seed=0):
        self.mesh = trimesh.load(path, force="mesh", process=False)
        pts, _ = trimesh.sample.sample_surface_even(self.mesh, n_samples, seed=seed)
        self.tree = cKDTree(pts)                                   # campione piu' vicino, veloce
        self.delta = 3.0 * np.sqrt(self.mesh.area / len(pts))      # margine: ~3 volte la spaziatura dei campioni
        self.watertight = bool(self.mesh.is_watertight)

    def distance(self, v, cap):
        """Vertici v (N, 3) in coordinate oggetto -> distanza (N,) in m, troncata a cap; negativa se dentro."""
        d_kd = self.tree.query(v)[0]                               # stima per eccesso: d <= d_kd <= d + delta
        d = np.full(len(v), cap)
        cand = np.flatnonzero(d_kd < cap + self.delta)             # solo i vertici che possono essere entro cap
        if cand.size:
            p, d_ex, tri = trimesh.proximity.closest_point(self.mesh, v[cand])
            d[cand] = np.minimum(d_ex, cap)
            # segno: normale nel punto piu' vicino = normali dei 3 vertici del triangolo pesate con le
            # coordinate baricentriche di p (robusta sugli spigoli); dentro se (v - p) . n < 0
            bary = trimesh.triangles.points_to_barycentric(self.mesh.triangles[tri], p)
            n = np.einsum("ij,ijk->ik", bary, self.mesh.vertex_normals[self.mesh.faces[tri]])
            inside = np.einsum("ij,ij->i", v[cand] - p, n) < 0
            d[cand[inside]] *= -1
        return d


def load_object_meshes(models_dir, ycb_ids):
    """{id YCB: ObjectMesh} per gli oggetti indicati (models_dir = cartella models di YCB)."""
    from dataset.dexycb_dataset import YCB_CLASSES   # import qui: evita l'import circolare con dexycb_dataset
    return {i: ObjectMesh(os.path.join(models_dir, YCB_CLASSES[i], "textured_simple.obj"))
            for i in sorted(set(ycb_ids))}


# ------------------------------------------------------------------- Distanze
def sequence_vertex_distances(seq_dir, meta, meshes, layers, betas, cap_mm=CAP_MM):
    """Distanze (F, n_obj, 778) float16 in mm di una sequenza; NaN se mano o oggetto non annotati."""
    side = meta["mano_sides"][0]
    p = np.load(os.path.join(seq_dir, "pose.npz"))
    pose_m, pose_y = p["pose_m"][:, 0], p["pose_y"]                # (F, 51), (F, n_obj, 7): quat xyzw + t (m)
    F, n_obj = pose_y.shape[:2]
    dist = np.full((F, n_obj, 778), np.nan, np.float16)
    for f in np.flatnonzero(~np.all(pose_m == 0, axis=1)):         # pose_m tutto 0 = mano non annotata
        verts = mano_vertices(layers[side], pose_m[f], betas)
        for k, oid in enumerate(meta["ycb_ids"]):
            if np.allclose(pose_y[f, k], [0, 0, 0, 1, 0, 0, 0]):   # oggetto non annotato
                continue
            R = Rotation.from_quat(pose_y[f, k, :4]).as_matrix()
            v_obj = (verts - pose_y[f, k, 4:]) @ R                 # R^T (v - t), vertici in righe
            dist[f, k] = 1000 * meshes[oid].distance(v_obj, cap_mm / 1000)
    return dist


def compute_contact_file(dataset_dir, models_dir, mano_dir, calib_dir, out_file, scenes=None, overwrite=False):
    """Distanze di tutte le sequenze: se out_file esiste (e overwrite=False) le carica, altrimenti le
    calcola (~14 min per 100 sequenze) e le salva in out_file (.npz compresso)."""
    if os.path.exists(out_file) and not overwrite:
        return dict(np.load(out_file))                             # gia' calcolato: pochi secondi
    if scenes is None:
        scenes = sorted(s for s in os.listdir(dataset_dir)
                        if os.path.isfile(os.path.join(dataset_dir, s, "meta.yml")))
    metas = {}
    for s in scenes:
        with open(os.path.join(dataset_dir, s, "meta.yml")) as f:
            metas[s] = yaml.safe_load(f)
    meshes = load_object_meshes(models_dir, [i for m in metas.values() for i in m["ycb_ids"]])
    layers = build_mano_layers(mano_dir)
    dist = {}
    for s in tqdm(scenes, desc="distanze mano-oggetto"):
        betas = load_betas(calib_dir, metas[s]["mano_calib"][0])
        dist[s] = sequence_vertex_distances(os.path.join(dataset_dir, s), metas[s], meshes, layers, betas)
    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
    np.savez_compressed(out_file, **dist)
    return dist


# -------------------------------------------------------------------- Etichette
def frame_labels(d, grasp_ind, tau):
    """Distanze (n_obj, 778) di un frame -> (indice in ycb_ids dell'oggetto attivo, -1 = nessuno;
    numero di oggetti in contatto). Regola: piu' vertici entro tau -> oggetto afferrato -> distanza minima."""
    n_c = (d < tau).sum(axis=1)                                    # NaN < tau e' False: non conta
    min_d = np.where(np.isnan(d), np.inf, d).min(axis=1)
    cand = np.flatnonzero(n_c > 0)
    if cand.size == 0:
        return -1, 0
    best = cand[n_c[cand] == n_c[cand].max()]
    if grasp_ind in best:
        return int(grasp_ind), cand.size
    return int(best[np.argmin(min_d[best])]), cand.size