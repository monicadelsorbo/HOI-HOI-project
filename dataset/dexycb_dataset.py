"""
Dataset PyTorch per il subset DexYCB del progetto (soggetto 20200709-subject-01).

Struttura attesa in dataset_dir (es. /content/data/20200709-subject-01), formato originale DexYCB:

    20200709_141754/                      # una sequenza
        meta.yml                          # ycb_ids, ycb_grasp_ind, mano_sides, mano_calib, ...
        836212060125/                     # una telecamera (serial)
            color_000000.jpg
            aligned_depth_to_color_000000.png
            labels_000000.npz             # seg, pose_y, pose_m, joint_3d, joint_2d
        ...

Lo split per sequenza si legge da dataset/splits/split_s01_seed0.json
(prodotto da dataset/make_dataset_split.py).

Ogni campione e' un crop quadrato centrato sulla mano (default 256x256, come HaMeR),
con le etichette riportate nel sistema del crop.

Mani sinistre: vengono specchiate in destre (flip_left=True, come HaMeR). Lo specchio e' fatto
sull'immagine intera attorno alla colonna cx del punto principale, PRIMA del crop: cosi' coincide
esattamente con X -> -X nel sistema camera e le label 2D e 3D restano coerenti. Per questi campioni
tutte le label e crop_affine si riferiscono alla scena specchiata (meta["flip"] = True); K non cambia.

Output di __getitem__ (dizionario):

    img          (3,H,W) float, normalizzata con media/std ImageNet
    depth        (1,H,W) float, metri, 0 = nessuna misura (stesso crop dell'RGB)
    joints_2d    (21,2)  pixel nel crop
    joints_3d    (21,3)  metri, sistema della camera (dopo eventuale flip/rotazione)
    mano_pose    (48,)   asse-angolo: 3 rotazione globale + 45 dita (15 giunti x 3), formato HaMeR
    mano_betas   (10,)   forma della mano del soggetto (da calibration/mano_<nome>/mano.yml)
    mano_trans   (3,)    traslazione MANO originale (TODO: non ancora aggiornata da flip/rotazione)
    obj_pose     (3,4)   [R|t] dell'oggetto afferrato, sistema della camera (dopo eventuale flip/rotazione)
    obj_id       int     id YCB (1..21, vedi YCB_CLASSES)
    is_right     bool    lato ORIGINALE della mano (False = sinistra, quindi specchiata)
    K            (3,3)   intrinseci della camera RGB (immagine intera, da calibrazione DexYCB)
    crop_affine  (2,3)   immagine intera della camera virtuale (specchiata se flip, ruotata di rot)
                         -> crop; joints_2d = proiezione di joints_3d con K, seguita da crop_affine
    meta         dict    scena, serial, frame, flip, rot

    contact          bool    la mano tocca un oggetto in questo istante (soglia tau_mm)
    active_obj_id    int     id YCB dell'oggetto attivo, -1 se nessun contatto
    active_obj_pose  (3,4)   [R|t] dell'oggetto attivo, trasformata come obj_pose; zeri se nessuno
    contact_dist     float   distanza minima con segno (mm) dall'oggetto attivo, o dall'afferrato
                             se non c'e' contatto (troncata a 20)

L'augmentation si applica solo se viene passato un oggetto `augment` (solo training).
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

IMG_W, IMG_H = 640, 480   # risoluzione delle immagini DexYCB (camere RealSense)

def _rot_z(deg):
    """Ritorna la matrice per la rotazione di un punto 3D di deg gradi attorno all'asse z della camera (asse ottico)"""
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], dtype=np.float32)


def _rotate_global_orient(aa, R):
    """ Ruota l'orientamento del polso con la matrice ricavta _rot_z(deg) """
    Rg, _ = cv2.Rodrigues(aa.astype(np.float64))
    out, _ = cv2.Rodrigues(R.astype(np.float64) @ Rg)
    return out.reshape(3).astype(np.float32)


def _load_mano_pca(mano_dir):
    """Legge dai pkl ufficiali di MANO la base PCA delle dita, per mano destra e sinistra.

    Args:
        mano_dir (str): cartella con MANO_RIGHT.pkl e MANO_LEFT.pkl 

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
    """Trasforma la posa MANO della mano sinistra nella posa della mano destra (la specchia): (x, -y, -z) per giunto."""
    pose = pose.reshape(-1, 3).copy()
    pose[:, 1:] *= -1
    return pose.reshape(-1)

def _mano_root_joints(mano_dir, betas):
    """Polso della mano MANO a riposo, J0(beta), per ogni lato e calibrazione.

    In MANO la posa ruota tutto attorno al polso (giunto 0), quindi polso = J0(beta) + trans,
    con J0(beta) = J_regressor[0] @ (v_template + shapedirs @ beta): dipende solo dalla forma.

    Args:
        mano_dir (str): cartella con MANO_RIGHT.pkl e MANO_LEFT.pkl.
        betas (dict): {nome calibrazione: beta (10,)}.

    Returns:
        dict: {(lato, nome calibrazione): J0 (3,) in metri}.
    """
    root = {}
    for side in ("right", "left"):
        with open(os.path.join(mano_dir, f"MANO_{side.upper()}.pkl"), "rb") as f:
            data = pickle.load(f, encoding="latin1")
        jr = data["J_regressor"]                                              # (16, 778), di solito matrice sparsa
        j_reg0 = np.asarray(jr.toarray() if hasattr(jr, "toarray") else jr, np.float32)[0]  # pesi del polso (778,)
        v_template = np.asarray(data["v_template"], np.float32)              # (778, 3) mano media a riposo, metri
        shapedirs = np.asarray(data["shapedirs"], np.float32)                # (778, 3, 10) direzioni di forma
        for name, b in betas.items():
            root[(side, name)] = j_reg0 @ (v_template + shapedirs @ b)       # (3,)
    return root

class DexYCBSubset(Dataset):
    def __init__(self, dataset_dir, split_file, mano_dir, split="train", img_size=256, bbox_scale=2.0,
                 frame_stride=1, flip_left=True, augment=None, calib_dir="dataset/calibration",
                 contact_file=None, tau_mm=5.0, min_joints_in_image=1):
        """
        Argomenti:
        dataset_dir:   cartella con le sequenze (es. data/raw/dex-ycb)
        split_file:    json con chiavi train/val/test -> liste di sequenze
        mano_dir:      cartella con MANO_RIGHT.pkl e MANO_LEFT.pkl
        split:         'train', 'val' o 'test'
        img_size:      lato in pixel del crop quadrato restituito (256, come HaMeR)
        bbox_scale:    quanto allargare il box dei keypoint per includere contesto attorno alla mano
        frame_stride:  tiene un frame ogni k per telecamera (sottocampionamento)
        flip_left:     se True, le mani sinistre vengono specchiate in destre (HaMeR vede solo destre)
        augment:       oggetto con sample_params() e photometric(img); None = nessuna augmentation.
                       Passatelo solo al dataset di training.
        calib_dir:     cartella della calibrazione DexYCB, con intrinsics/<serial>_640x480.yml
                       e mano_<nome>/mano.yml (betas del soggetto)
        contact_file:  .npz delle distanze mano-oggetto (dataset/contact.py, compute_contact_file);
                       None = nessuna etichetta di contatto
        tau_mm:        soglia di contatto in mm (5)
        min_joints_in_image: minimo numero di joint 2D dentro l'immagine 640x480 per tenere il frame
                    (1 = si scartano le mani tutte fuori dall'inquadratura; 0 = nessun filtro)

        Attributi della classe:
        dataset_dir:  str            /content/data/20200709-subject-01
        calib_dir:    str            dataset/calibration
        split:        str
        img_size:     int            256
        bbox_scale:   dec            2.0
        flip_left:    bool
        augment:      oggetto        HandAugment/None
        scenes:       lista di str   nomi delle sequenze dello split ricavate dal json
        meta:         diz di diz     (La chiave esterna è il nome della sequenza, il valore è un piccolo dizionario con le 4 informazioni lette da meta.yml, cioè ycb_ids, grasp_ind, side e mano_calib.)
        K:            dizionario     (La chiave è il serial di una delle 8 camere e il valore è una matrice Numpy 3x3 contenente gli intrinseci)  
        mano_pca:     dizionario     (chiave right/left e valore una tupla (componenti, media)=(array 45×45,  array (45,)) )
        betas:        dizionario     (chiave: nome della calibrazione MANO, nel nostro caso '20200709_140042_subject-01_right'; valore: array di 10 numeri)
        root_j:       dizionario     ((lato, calibrazione) -> polso MANO a riposo J0(beta), (3,) in metri)    
        index:        lista di tuple (scene, camera, frame) per ogni campione con mano annotata e almeno min_joints_in_image joint dentro l'immagine
        contact:      diz o None     ((scena, frame) -> (indice in ycb_ids dell'oggetto attivo o -1, distanza minima in mm))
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
        # Oggetto di augmentation (None per validation e test).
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
        # Polso MANO a riposo J0(beta) per lato e calibrazione: serve per ricavare mano_trans.
        self.root_j = _mano_root_joints(mano_dir, self.betas)
        # Elenco di tutti i campioni (scena, telecamera, frame) con mano annotata, uno ogni frame_stride.
        # Minimo numero di joint visibili nell'immagine per tenere un frame (filtro mani fuori inquadratura).
        self.min_joints_in_image = min_joints_in_image
        self.index = self._build_index(frame_stride)

        # Soglia di contatto e etichette dell'oggetto attivo per ogni istante (scena, frame), se c'e' il file.
        self.tau_mm = tau_mm
        self.contact = self._load_contact(contact_file, tau_mm) if contact_file is not None else None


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
                    with np.load(path) as lab:                     # carica la label e chiude il file alla fine
                        j2d = lab["joint_2d"][0]                   # (21, 2) pixel nell'immagine intera
                    # In DexYCB i joint 2D valgono -1 quando la mano non e' annotata: il frame si scarta.
                    if np.all(j2d == -1):
                        continue
                    # Mano annotata ma fuori dall'inquadratura: il crop sarebbe quasi tutto nero.
                    inside = ((j2d[:, 0] >= 0) & (j2d[:, 0] < IMG_W) &
                              (j2d[:, 1] >= 0) & (j2d[:, 1] < IMG_H))
                    if inside.sum() < self.min_joints_in_image:
                        continue
                    frame_id = int(os.path.basename(path)[7:13])   # "labels_000042.npz" -> 42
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

    def _load_contact(self, contact_file, tau_mm):
        """Etichette dell'oggetto attivo per ogni istante delle scene dello split, dal file delle distanze.

        Returns:
            dict: {(scena, frame): (indice in ycb_ids dell'oggetto attivo o -1, distanza minima in mm)}.
        """
        # Import qui: contact.py importa YCB_CLASSES da questo file (import circolare) e richiede trimesh.
        from dataset.contact import CAP_MM, frame_labels
        if not os.path.exists(contact_file):
            raise FileNotFoundError(f"{contact_file} non esiste: crearlo con dataset.contact.compute_contact_file")
        labels = {}
        with np.load(contact_file) as z:                            # si leggono solo le scene dello split
            for scene in self.scenes:
                d_s = z[scene].astype(np.float32)                   # (F, n_obj, 778), mm, NaN = non annotato
                grasp = self.meta[scene]["grasp_ind"]
                for f in range(len(d_s)):
                    a, _ = frame_labels(d_s[f], grasp, tau_mm)  # frame_balels restituisce l'indice dell'oggetto attivo (-1 se nessuno), il secondo valore corrisponde a quanti oggetti sono in contatto.
                    d = d_s[f, a if a >= 0 else grasp]              # d: le 778 distanze dell'oggetto attivo, oppure dell'afferrato se non c'è contatto.
                    dist = CAP_MM if np.isnan(d).all() else float(np.nanmin(d)) # la distanza minima, ignorando i NaN (nanmin). Se sono tutte NaN (oggetto non annotato) si mette 20.
                    labels[(scene, f)] = (a, dist)
        return labels
    # -------------------------------------------------------------- campione
    def __len__(self):
        """Restituisce il numero di campioni del dataset."""
        return len(self.index)

    def _crop_affine(self, center, size, rot_deg, pivot):
        """Matrice A 2x3 immagine intera -> crop img_size x img_size.

        Prima ruota l'immagine intera di rot_deg gradi attorno a `pivot` (il punto principale
        (cx, cy)): cosi' la rotazione dei pixel coincide con la rotazione della scena 3D attorno
        all'asse ottico (_rot_z). Poi ritaglia il quadrato di lato `size` centrato sul centro
        della box ruotato, e lo scala a img_size.

        Args:
            center (np.ndarray): centro (x, y) della box nell'immagine intera.
            size (float): lato in pixel del quadrato da ritagliare.
            rot_deg (float): angolo in gradi (0 senza augmentation).
            pivot (np.ndarray): punto principale (cx, cy) della camera.

        Returns:
            A (np.ndarray): 2x3, immagine intera -> crop (prima la rotazione R, poi il ritaglio C):
                si usa per ritagliare immagine e depth e per trasformare i joint 2D originali.
            C (np.ndarray): 2x3, immagine intera GIA' ruotata -> crop (solo il ritaglio): e' la
                crop_affine restituita, coerente con le label 3D ruotate
                (joints_2d = proiezione di joints_3d con K, seguita da C).
        """
        S = self.img_size # S = 256
        s = S / size # scala del ritaglio
        # Rotazione dell'immagine intera attorno al punto principale (scala 1) -> AUGMENTATION; se l'angolo è zero (no augmentation) la matrice è l'identità.
        R = cv2.getRotationMatrix2D((float(pivot[0]), float(pivot[1])), rot_deg, 1.0)
        # Il centro della box ruota insieme all'immagine.
        c_r = R[:, :2] @ center + R[:, 2]
        # Ritaglio -> centro del crop (S/2, S/2).
        C = np.array([[s, 0, S / 2 - s * c_r[0]],
                      [0, s, S / 2 - s * c_r[1]]], dtype=np.float32)
        # A = prima R, poi C (matrici 3x3 per comporle, poi di nuovo 2x3).
        A = (np.vstack([C, [0, 0, 1]]) @ np.vstack([R, [0, 0, 1]]))[:2]
        return A.astype(np.float32), C

    def __getitem__(self, i):
        # Prende (scena, telecamera, frame) dall'indice.
        scene, serial, fid = self.index[i]
        cam_dir = os.path.join(self.dataset_dir, scene, serial)
        meta = self.meta[scene]

        # Carica immagine RGB e profondita'.
        img = cv2.cvtColor(cv2.imread(os.path.join(cam_dir, f"color_{fid:06d}.jpg")),cv2.COLOR_BGR2RGB) #cv2.imread legge il jpg come array (480, 640, 3), ma in ordine BGR, cvtColor lo porta in RGB
        depth_path = os.path.join(cam_dir, f"aligned_depth_to_color_{fid:06d}.png")
        depth = (cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH).astype(np.float32) / 1000.0 #Divide per 1000 (mm → metri)
                 if os.path.exists(depth_path) else np.zeros(img.shape[:2], np.float32))

        # Carica la label (joint 2D/3D, parametri MANO, posa degli oggetti).
        with np.load(os.path.join(cam_dir, f"labels_{fid:06d}.npz")) as lab:
            j2d = lab["joint_2d"][0].astype(np.float32)   # joint 2D (pixel, immagine intera)
            j3d = lab["joint_3d"][0].astype(np.float32)   # joint 3D (metri, sistema della camera)
            pose_m = lab["pose_m"][0].astype(np.float32)  # parametri MANO (51 numeri)
            # Pose [R|t] di TUTTI gli oggetti della scena (n_obj, 3, 4): si trasformano insieme (flip, rotazione),
            # poi si prendono l'oggetto afferrato e l'oggetto attivo.
            obj_poses = lab["pose_y"].astype(np.float32)
        # pose_m = 3 rotazione globale + 45 coefficienti PCA + 3 traslazione: le dita vanno
        # convertite in asse-angolo con la base PCA del lato giusto, prima di ogni flip.
        mano_pose = _pca_to_axis_angle(pose_m[:48], *self.mano_pca[meta["side"]])
        grasp = meta["grasp_ind"]  # indice dell'oggetto afferrato nella lista ycb_ids
        
        is_right = meta["side"] == "right"  # True se la mano e' destra

        # Flip delle mani sinistre 
        flip = self.flip_left and not is_right
        F = np.eye(3, dtype=np.float32) #matrice identità
        if flip:
            cx = self.K[serial][0, 2] # centro della camera
            F = np.array([[-1, 0, 2 * cx], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
            j2d[:, 0] = 2 * cx - j2d[:, 0]                 # joint 2D nell'immagine specchiata
            j3d[:, 0] *= -1                                # joint 3D: X -> -X
            mano_pose = _flip_mano_pose(mano_pose)         # asse-angolo: (x, y, z) -> (x, -y, -z)
            M = np.diag([-1, 1, 1]).astype(np.float32)     # oggetto: R -> M R M, t -> M t
            obj_poses = np.concatenate([M @ obj_poses[:, :, :3] @ M, (obj_poses[:, :, 3] @ M.T)[:, :, None]], 2)

        # Box attorno alla mano
        lo, hi = j2d.min(0), j2d.max(0)
        center = (lo + hi) / 2
        size = float((hi - lo).max()) * self.bbox_scale # La box è larga il doppio rispetto al quadrato che contiene i joint2d

        rot = 0.0
        if self.augment is not None:
            p = self.augment.sample_params()
            size *= p.get("scale", 1.0)
            center = center + np.asarray(p.get("shift", (0.0, 0.0)), np.float32) * size
            rot = p.get("rot", 0.0)

        # A: immagine (specchiata se flip) -> crop, rotazione inclusa. C: solo ritaglio (crop_affine restituita).
        A, C = self._crop_affine(center, size, rot, self.K[serial][:2, 2])   # pivot = (cx, cy)
        # Lato del crop in pixel (256).
        S = self.img_size
        # Immagine originale -> crop: prima lo specchio F (identita' per le destre), poi il ritaglio A.
        # Si compongono come matrici 3x3 (aggiungendo la riga [0, 0, 1]) e si torna a 2x3 per warpAffine.
        A_img = (np.vstack([A, [0, 0, 1]]) @ F)[:2]
        # RGB: INTER_LINEAR interpola i colori; depth: INTER_NEAREST copia il pixel piu' vicino,
        # per non inventare profondita' a meta' tra mano e sfondo.
        img_c = cv2.warpAffine(img, A_img, (S, S), flags=cv2.INTER_LINEAR)
        depth_c = cv2.warpAffine(depth, A_img, (S, S), flags=cv2.INTER_NEAREST)
        # Joint 2D: sono gia' nell'immagine specchiata, quindi basta A.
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
            obj_poses = np.concatenate([Rz @ obj_poses[:, :, :3], (obj_poses[:, :, 3] @ Rz.T)[:, :, None]], 2)
        
        # Traslazione MANO coerente con flip e rotazione: polso = J0(beta) + trans, e il polso j3d[0]
        # e' gia' specchiato e ruotato, quindi trans = polso - J0(beta), con il modello del lato
        # che la mano ha adesso (destra dopo il flip).
        lato_mano = "right" if (is_right or flip) else "left"
        mano_trans = (j3d[0] - self.root_j[(lato_mano, meta["mano_calib"])]).astype(np.float32)

        if self.augment is not None:
            img_c = self.augment.photometric(np.ascontiguousarray(img_c))

        # Pixel da 0-255 a 0-1, poi normalizzati con media e std ImageNet (come richiede il backbone ViT di HaMeR).
        img_t = (np.ascontiguousarray(img_c).astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD

        out = {
            "img": torch.from_numpy(img_t.transpose(2, 0, 1).copy()),
            "depth": torch.from_numpy(np.ascontiguousarray(depth_c)[None].copy()),
            "joints_2d": torch.from_numpy(j2d_c.astype(np.float32)),
            "joints_3d": torch.from_numpy(j3d.astype(np.float32)),
            "mano_pose": torch.from_numpy(mano_pose.astype(np.float32)),
            "mano_betas": torch.from_numpy(self.betas[meta["mano_calib"]]),
            "mano_trans": torch.from_numpy(mano_trans),
            "obj_pose": torch.from_numpy(obj_poses[grasp]),
            "obj_id": int(meta["ycb_ids"][grasp]),
            "is_right": is_right,
            "K": torch.from_numpy(self.K[serial]),
            "crop_affine": torch.from_numpy(C),
            "meta": {"scene": scene, "serial": serial, "frame": fid,
                     "flip": bool(flip), "rot": float(rot)},
        }

        # Oggetto attivo (solo con il file dei contatti): l'etichetta e' dell'istante, uguale per le 8 camere.
        if self.contact is not None:
            a, dist = self.contact.get((scene, fid), (-1, float("nan")))
            out["contact"] = a >= 0
            out["active_obj_id"] = int(meta["ycb_ids"][a]) if a >= 0 else -1
            out["active_obj_pose"] = torch.from_numpy(obj_poses[a] if a >= 0 else np.zeros((3, 4), np.float32))
            out["contact_dist"] = torch.tensor(dist, dtype=torch.float32)
        return out