"""
Dataset PyTorch per il subset DexYCB (soggetto 01).

Struttura attesa (formato originale DexYCB, senza cartella del soggetto):

    data/raw/dex-ycb/
        20200709_141754/                  # una scena (sequenza)
            meta.yml                      # ycb_ids, ycb_grasp_ind, mano_sides, ...
            836212060125/                 # una telecamera (serial)
                color_000000.jpg
                aligned_depth_to_color_000000.png
                labels_000000.npz         # pose_y, pose_m, joint_3d, joint_2d (+ seg, non usata)
            ...

Lo split per scena si legge da dataset/splits/split_s01.json
(prodotto da make_val_test_split.py).

Ogni campione e' un crop quadrato centrato sulla mano (default 256x256, come HaMeR),
con le etichette riportate nel sistema del crop:

    img          (3,H,W) float, normalizzata con media/std ImageNet
    depth        (1,H,W) float, metri, 0 = nessuna misura (stesso crop dell'RGB)
    joints_2d    (21,2)  pixel nel crop
    joints_3d    (21,3)  metri, sistema della camera (dopo eventuale rotazione/flip)
    mano_pose    (48,)   asse-angolo: 3 rotazione globale + 45 dita (15 giunti x 3), formato HaMeR
    mano_betas   (10,)   forma della mano MANO del soggetto (da calibration/mano_<nome>/mano.yml)
    mano_trans   (3,)    traslazione MANO originale (NON aggiornata da rotazione/flip)
    obj_pose     (3,4)   [R|t] dell'oggetto afferrato, sistema della camera
    obj_id       int     id YCB (1..21, vedi YCB_CLASSES)
    is_right     bool    lato originale della mano
    K            (3,3)   intrinseci della camera RGB (immagine intera, da calibrazione DexYCB)
    crop_affine  (2,3)   trasformazione immagine intera -> crop
    meta         dict    scena, serial, frame, flip, rot

Le mani sinistre vengono specchiate in destre (flip_left=True), come fa HaMeR.
L'augmentation si applica solo se viene passato un oggetto `augment`.
"""

import glob
import json
import os
import pickle

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset

YCB_CLASSES = {
    1: "002_master_chef_can", 2: "003_cracker_box", 3: "004_sugar_box",
    4: "005_tomato_soup_can", 5: "006_mustard_bottle", 6: "007_tuna_fish_can",
    7: "008_pudding_box", 8: "009_gelatin_box", 9: "010_potted_meat_can",
    10: "011_banana", 11: "019_pitcher_base", 12: "021_bleach_cleanser",
    13: "024_bowl", 14: "025_mug", 15: "035_power_drill", 16: "036_wood_block",
    17: "037_scissors", 18: "040_large_marker", 19: "051_large_clamp",
    20: "052_extra_large_clamp", 21: "061_foam_brick",
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _rot_z(deg):
    """Rotazione attorno all'asse ottico coerente con cv2.getRotationMatrix2D(angle=deg)."""
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], dtype=np.float32)


def _rotate_global_orient(aa, R):
    Rg, _ = cv2.Rodrigues(aa.astype(np.float64))
    out, _ = cv2.Rodrigues(R.astype(np.float64) @ Rg)
    return out.reshape(3).astype(np.float32)


def _load_mano_pca(mano_dir):
    """Legge dai pkl ufficiali di MANO la base PCA delle dita, per mano destra e sinistra.

    Args:
        mano_dir (str): cartella con MANO_RIGHT.pkl e MANO_LEFT.pkl (es. su Google Drive).

    Returns:
        dict: {"right": (components (45, 45), mean (45,)), "left": (...)}.
    """
    pca = {}
    for side in ("right", "left"):
        with open(os.path.join(mano_dir, f"MANO_{side.upper()}.pkl"), "rb") as f:
            # Nota: I pkl di MANO contengono oggetti chumpy: serve chumpy installato (dipendenza di HaMeR).
            data = pickle.load(f, encoding="latin1")
        pca[side] = (np.asarray(data["hands_components"], dtype=np.float32),
                     np.asarray(data["hands_mean"], dtype=np.float32))
    return pca


def _pca_to_axis_angle(pose_pca, components, mean):
    """Converte la posa MANO di DexYCB (PCA) nell'asse-angolo per giunto usato da HaMeR.

    DexYCB salva le dita come 45 coefficienti PCA (manopth con use_pca=True, ncomps=45,
    flat_hand_mean=False). La posa vera e' coefficienti @ componenti + posa media.

    Args:
        pose_pca (np.ndarray): (48,) 3 rotazione globale + 45 coefficienti PCA.
        components (np.ndarray): (45, 45) componenti PCA del modello MANO dello stesso lato.
        mean (np.ndarray): (45,) posa media delle dita dello stesso lato.

    Returns:
        np.ndarray: (48,) 3 rotazione globale + 45 asse-angolo (15 giunti x 3).
    """
    fingers = pose_pca[3:48] @ components + mean
    return np.concatenate([pose_pca[:3], fingers]).astype(np.float32)


def _flip_mano_pose(pose):
    """Specchia i parametri MANO asse-angolo (sinistra <-> destra): (x, -y, -z) per giunto."""
    pose = pose.reshape(-1, 3).copy()
    pose[:, 1:] *= -1
    return pose.reshape(-1)


class DexYCBSubset(Dataset):
    def __init__(self, dataset_dir, split_file, mano_dir, split="train", img_size=256, bbox_scale=2.0,
                 frame_stride=1, flip_left=True, augment=None, calib_dir="dataset/calibration"):
        """
        dataset_dir:   cartella con le sequenze (es. data/raw/dex-ycb)
        split_file:    json con chiavi train/val/test -> liste di sequenze
        mano_dir:      cartella con MANO_RIGHT.pkl e MANO_LEFT.pkl (obbligatorio: ognuno mette la sua)
        split:         'train', 'val' o 'test'
        img_size:      lato in pixel del crop quadrato restituito (256, come HaMeR)
        bbox_scale:    quanto allargare il box dei keypoint per includere contesto attorno alla mano
        frame_stride:  tiene un frame ogni k per telecamera (sottocampionamento)
        flip_left:     se True, le mani sinistre vengono specchiate in destre (HaMeR vede solo destre)
        augment:       oggetto con sample_params() e photometric(img); None = nessuna augmentation.
                       Passatelo solo al dataset di training.
        calib_dir:     cartella della calibrazione DexYCB, con intrinsics/<serial>_640x480.yml
                       e mano_<nome>/mano.yml (betas del soggetto)
        """
        # Cartella radice del dataset: tutti i percorsi dei file partono da qui.
        self.dataset_dir = dataset_dir
        # Cartella della calibrazione DexYCB (intrinseci e betas MANO).
        self.calib_dir = calib_dir
        # Nome del sottoinsieme ('train', 'val', 'test'), utile per log e debug.
        self.split = split
        # Lato del crop di output: le immagini restituite sono img_size x img_size.
        self.img_size = img_size
        # Fattore di allargamento del box attorno alla mano (2.0 = box lungo il doppio dei keypoint).
        self.bbox_scale = bbox_scale
        # Se True, specchia le mani sinistre (immagine, joint e parametri MANO) in destre.
        self.flip_left = flip_left
        # Oggetto di augmentation (None per validation e test: crop "puliti").
        self.augment = augment

        # Lista delle scene (nomi delle cartelle di sequenza) di questo split, dal file json.
        with open(split_file) as f:
            self.scenes = json.load(f)[split]

        # Per ogni scena: id degli oggetti, indice dell'oggetto afferrato e lato della mano (da meta.yml).
        self.meta = {s: self._load_meta(s) for s in self.scenes}
        # Per ogni telecamera (serial): matrice degli intrinseci 3x3, dai file di calibrazione DexYCB.
        self.K = self._load_intrinsics()
        # Base PCA di MANO (destra e sinistra) per convertire pose_m di DexYCB in asse-angolo.
        self.mano_pca = _load_mano_pca(mano_dir)
        # Per ogni calibrazione MANO usata dalle scene: betas (10,) che descrivono la forma della mano.
        self.betas = self._load_betas()
        # Elenco di tutti i campioni (scena, telecamera, frame) con mano annotata, uno ogni frame_stride.
        self.index = self._build_index(frame_stride)

    # ------------------------------------------------------------------ indice
    def _load_meta(self, scene):
        """Carica le informazioni meta di una scena."""
        with open(os.path.join(self.dataset_dir, scene, "meta.yml")) as f:
            m = yaml.safe_load(f)
        return {"ycb_ids": m["ycb_ids"], "grasp_ind": m["ycb_grasp_ind"],
                "side": m["mano_sides"][0], "mano_calib": m["mano_calib"][0]}

    def _cameras(self, scene):
        """Ritorna le telecamere (cartelle con il serial della RealSense) di una scena, in ordine."""
        d = os.path.join(self.dataset_dir, scene)
        return sorted(c for c in os.listdir(d) if os.path.isdir(os.path.join(d, c)))

    def _build_index(self, stride):
        """Lista (scena, telecamera, frame) dei campioni con mano annotata, uno ogni stride frame."""
        index = []
        for scene in self.scenes:  # per ogni scena
            for camera in self._cameras(scene):  # per ogni telecamera
                camera_dir = os.path.join(self.dataset_dir, scene, camera)  # percorso scena/telecamera/
                # I nomi hanno 6 cifre con zeri davanti: l'ordine alfabetico coincide con quello numerico.
                label_files = sorted(glob.glob(os.path.join(camera_dir, "labels_*.npz")))
                for path in label_files[::stride]:  # un file label ogni stride
                    lab = np.load(path)  # carica la label
                    # In DexYCB i joint 2D valgono -1 quando la mano non e' annotata: il frame si scarta.
                    if not np.all(lab["joint_2d"] == -1):
                        frame_id = int(os.path.basename(path)[7:13])  # "labels_000042.npz" -> 42
                        index.append((scene, camera, frame_id))
        return index

    def _load_intrinsics(self):
        """Matrice K 3x3 della camera RGB per ogni telecamera dello split, dai file di calibrazione DexYCB."""
        cameras = {c for scene in self.scenes for c in self._cameras(scene)}
        K = {}
        for camera in sorted(cameras):
            with open(os.path.join(self.calib_dir, "intrinsics", f"{camera}_640x480.yml")) as f:
                # FullLoader (come il toolkit DexYCB) accetta il tag !!python/tuple dei file di calibrazione.
                c = yaml.load(f, Loader=yaml.FullLoader)["color"]
            K[camera] = np.array([[c["fx"], 0, c["ppx"]],
                                  [0, c["fy"], c["ppy"]],
                                  [0, 0, 1]], dtype=np.float32)
        return K

    def _load_betas(self):
        """Betas MANO (forma della mano) per ogni calibrazione usata dalle scene dello split."""
        betas = {}
        for name in sorted({m["mano_calib"] for m in self.meta.values()}):
            with open(os.path.join(self.calib_dir, f"mano_{name}", "mano.yml")) as f:
                betas[name] = np.array(yaml.load(f, Loader=yaml.FullLoader)["betas"], dtype=np.float32)
        return betas

    # -------------------------------------------------------------- campione
    def __len__(self):
        """Restituisce il numero di campioni del dataset."""
        return len(self.index)

    def _crop_affine(self, center, size, rot_deg):
        """Prende il quadrato attorno alla mano, lo ruota di `rot_deg` gradi e lo ridimensiona a img_size x img_size.

        Args:
            center (np.ndarray): centro (x, y) della mano in pixel nell'immagine originale.
            size (float): lato in pixel del quadrato da ritagliare.
            rot_deg (float): angolo di rotazione in gradi (0 senza augmentation).

        Returns:
            np.ndarray: matrice affine A 2x3 float32 con le istruzioni del ritaglio: per ogni
                punto (x, y) dell'immagine originale dice dove finisce nel crop, cioe'
                [x', y'] = A @ [x, y, 1]. Le prime due colonne contengono rotazione e scala,
                la terza la traslazione che porta il centro della mano al centro del crop.
                Va passata a cv2.warpAffine per immagine e profondita' e usata per trasformare
                i joint 2D.
        """
        # Fattore di ridimensionamento: il quadrato di `size` pixel deve diventare img_size pixel.
        # Esempio: size = 160, img_size = 256 -> s = 1.6 (ingrandisce);
        #          size = 400, img_size = 256 -> s = 0.64 (rimpicciolisce).
        s = self.img_size / size
        # Matrice 2x3 che ruota di rot_deg gradi e scala di s attorno a `center`:
        # il centro della mano resta fermo nella sua posizione originale. Restituisce solo la matrice.
        A = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), rot_deg, s)
        # Aggiunge allo spostamento (colonna 2) la traslazione che porta il centro della mano
        # da `center` al centro del crop (img_size/2, img_size/2). Rotazione e scala restano invariate.
        A[:, 2] += self.img_size / 2 - center
        return A.astype(np.float32)

    def __getitem__(self, i):
        # Prende (scena, telecamera, frame) dall'indice.
        scene, serial, fid = self.index[i]
        cam_dir = os.path.join(self.dataset_dir, scene, serial)
        meta = self.meta[scene]

        # Carica immagine RGB e profondita'.
        img = cv2.cvtColor(cv2.imread(os.path.join(cam_dir, f"color_{fid:06d}.jpg")),
                           cv2.COLOR_BGR2RGB)
        depth_path = os.path.join(cam_dir, f"aligned_depth_to_color_{fid:06d}.png")
        depth = (cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH).astype(np.float32) / 1000.0
                 if os.path.exists(depth_path) else np.zeros(img.shape[:2], np.float32))
        # Carica la label (joint 2D/3D, parametri MANO, posa degli oggetti).
        lab = np.load(os.path.join(cam_dir, f"labels_{fid:06d}.npz"))

        j2d = lab["joint_2d"][0].astype(np.float32)  # joint 2D (pixel, immagine intera)
        j3d = lab["joint_3d"][0].astype(np.float32)  # joint 3D (metri, sistema della camera)
        pose_m = lab["pose_m"][0].astype(np.float32)  # parametri MANO (51 numeri)
        # pose_m = 3 rotazione globale + 45 coefficienti PCA + 3 traslazione: le dita vanno
        # convertite in asse-angolo con la base PCA del lato giusto, prima di ogni flip.
        mano_pose = _pca_to_axis_angle(pose_m[:48], *self.mano_pca[meta["side"]])
        mano_trans = pose_m[48:51].copy()
        grasp = meta["grasp_ind"]  # indice dell'oggetto afferrato nella lista ycb_ids
        # Tra le pose di tutti gli oggetti della scena teniamo solo quella dell'oggetto afferrato (Parte 3).
        obj_pose = lab["pose_y"][grasp].astype(np.float32)
        is_right = meta["side"] == "right"  # True se la mano e' destra

        # Bounding box quadrato dai keypoint 2D.
        lo, hi = j2d.min(0), j2d.max(0)
        center = (lo + hi) / 2
        size = float((hi - lo).max()) * self.bbox_scale

        rot, flip = 0.0, (self.flip_left and not is_right)
        if self.augment is not None:
            p = self.augment.sample_params()
            size *= p.get("scale", 1.0)
            center = center + np.asarray(p.get("shift", (0.0, 0.0)), np.float32) * size
            rot = p.get("rot", 0.0)
            flip = flip != p.get("flip", False)  # flip casuale opzionale

        # Istruzioni del ritaglio: quadrato attorno alla mano, ruotato di rot gradi e ridimensionato a img_size x img_size.
        A = self._crop_affine(center, size, rot)
        # Lato del crop in pixel (256), abbreviato per comodita'.
        S = self.img_size
        # Ritaglia l'immagine RGB applicando A; INTER_LINEAR interpola i colori per avere un'immagine liscia.
        img_c = cv2.warpAffine(img, A, (S, S), flags=cv2.INTER_LINEAR)
        # Ritaglia la profondita' con la stessa A; INTER_NEAREST copia il pixel piu' vicino per non inventare profondita' a meta' tra mano e sfondo.
        depth_c = cv2.warpAffine(depth, A, (S, S), flags=cv2.INTER_NEAREST)
        # Applica A ai 21 joint 2D, cosi' passano dalle coordinate dell'immagine intera a quelle del crop e restano sopra la mano.
        j2d_c = j2d @ A[:, :2].T + A[:, 2]

        # Rotazione nel piano: se l'immagine e' stata ruotata di rot gradi, le etichette 3D vanno ruotate
        # della stessa quantita' attorno all'asse ottico (asse z della camera), altrimenti non corrispondono piu'.
        if rot != 0.0:
            # Matrice 3x3 di rotazione attorno a z, con lo stesso verso usato da cv2.getRotationMatrix2D.
            Rz = _rot_z(rot)
            # Ruota i 21 joint 3D (uno per riga, quindi si moltiplica per la trasposta).
            j3d = j3d @ Rz.T
            # Ruota l'orientamento globale della mano MANO (primi 3 valori); le dita sono relative al polso e non cambiano.
            mano_pose[:3] = _rotate_global_orient(mano_pose[:3], Rz)
            # Ruota la posa dell'oggetto: rotazione R -> Rz @ R, posizione t -> Rz @ t.
            obj_pose = np.concatenate([Rz @ obj_pose[:, :3], (Rz @ obj_pose[:, 3])[:, None]], 1)

        # Flip orizzontale (mani sinistre -> destre, come HaMeR): si specchia tutto lungo l'asse x.
        if flip:
            # Specchia crop RGB e profondita' (colonne in ordine inverso).
            img_c, depth_c = img_c[:, ::-1], depth_c[:, ::-1]
            # Joint 2D: la colonna x diventa S - 1 - x (il pixel 0 va in 255 e viceversa).
            j2d_c[:, 0] = S - 1 - j2d_c[:, 0]
            # Joint 3D: specchiare l'immagine equivale a cambiare segno alla coordinata x nella camera.
            j3d[:, 0] *= -1
            # Parametri MANO in asse-angolo: per ogni giunto (x, y, z) -> (x, -y, -z), una sinistra diventa destra.
            mano_pose = _flip_mano_pose(mano_pose)
            # Matrice di specchiatura x -> -x.
            M = np.diag([-1, 1, 1]).astype(np.float32)
            # Posa dell'oggetto specchiata: R -> M R M, t -> M t (vale per la mesh dell'oggetto specchiata).
            obj_pose = np.concatenate([M @ obj_pose[:, :3] @ M, (M @ obj_pose[:, 3])[:, None]], 1)

        if self.augment is not None:
            img_c = self.augment.photometric(np.ascontiguousarray(img_c))

        # Pixel da 0-255 a 0-1, poi normalizzati con media e std ImageNet (come richiede il backbone ViT di HaMeR).
        img_t = (np.ascontiguousarray(img_c).astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD

        return {
            "img": torch.from_numpy(img_t.transpose(2, 0, 1).copy()),
            "depth": torch.from_numpy(np.ascontiguousarray(depth_c)[None].copy()),
            "joints_2d": torch.from_numpy(j2d_c.astype(np.float32)),
            "joints_3d": torch.from_numpy(j3d.astype(np.float32)),
            "mano_pose": torch.from_numpy(mano_pose.astype(np.float32)),
            "mano_betas": torch.from_numpy(self.betas[meta["mano_calib"]]),
            "mano_trans": torch.from_numpy(mano_trans),
            "obj_pose": torch.from_numpy(obj_pose.astype(np.float32)),
            "obj_id": int(meta["ycb_ids"][grasp]),
            "is_right": is_right,
            "K": torch.from_numpy(self.K[serial]),
            "crop_affine": torch.from_numpy(A),
            "meta": {"scene": scene, "serial": serial, "frame": fid,
                     "flip": bool(flip), "rot": float(rot)},
        }