"""Mesh MANO ground truth (778 vertici e 21 joint) dalle label di DexYCBSubset, in metri.

Il risultato e' nello stesso sistema di joints_3d: camera del campione, specchiata per le sinistre con flip.
Le sinistre specchiate si costruiscono con il modello MANO SINISTRO (quello delle annotazioni DexYCB) e poi
si specchiano: con il modello destro resterebbero ~5 mm di errore per l'asimmetria tra i due modelli.
"""
import torch


class ManoGT:
    """Costruisce vertici e joint veri da un batch del DataLoader."""

    def __init__(self, mano_dir, device="cpu"):
        from manopth.manolayer import ManoLayer
        # mano_pose del dataset e' gia' asse-angolo completo (media inclusa): niente PCA e niente media da aggiungere
        self.layers = {s: ManoLayer(mano_root=mano_dir, side=s, use_pca=False, flat_hand_mean=True).to(device)
                       for s in ("right", "left")}
        self.device = device

    def _mano(self, side, pose, betas, trans):
        """MANO del lato indicato -> (vertici (B, 778, 3), joint (B, 21, 3)) in metri."""
        v, j = self.layers[side](pose, betas, trans)
        return v / 1000.0, j / 1000.0                       # manopth restituisce mm

    @torch.no_grad()
    def __call__(self, batch):
        """batch del DataLoader -> (vertici (B, 778, 3), joint (B, 21, 3)) in metri."""
        dev = self.device
        pose = batch["mano_pose"].float().to(dev)           # (B, 48)
        betas = batch["mano_betas"].float().to(dev)         # (B, 10)
        trans = batch["mano_trans"].float().to(dev)         # (B, 3)
        j3d = batch["joints_3d"].float().to(dev)            # (B, 21, 3)
        right = batch["is_right"].bool().to(dev)            # lato originale
        flip = batch["meta"]["flip"].bool().to(dev)
        B = pose.shape[0]
        verts = torch.zeros(B, 778, 3, device=dev)
        joints = torch.zeros(B, 21, 3, device=dev)
        M = torch.tensor([-1.0, 1.0, 1.0], device=dev)      # specchio X -> -X

        # 1) Destre, e sinistre non specchiate: modello del proprio lato, label cosi' come sono.
        for side, m in (("right", right), ("left", ~right & ~flip)):
            if m.any():
                verts[m], joints[m] = self._mano(side, pose[m], betas[m], trans[m])

        # 2) Sinistre specchiate: si torna alla mano sinistra vera (lo specchio applicato due volte
        #    riporta all'originale), si costruisce con il modello sinistro e si specchia il risultato.
        m = ~right & flip
        if m.any():
            pose_l = (pose[m].view(-1, 16, 3) * torch.tensor([1.0, -1.0, -1.0], device=dev)).view(-1, 48)
            j3d_l = j3d[m] * M                                                     # joint della mano sinistra vera
            j0_l = self._mano("left", torch.zeros_like(pose_l), betas[m],
                              torch.zeros_like(trans[m]))[1][:, 0]                 # polso a riposo J0(beta), sinistro
            v_l, j_l = self._mano("left", pose_l, betas[m], j3d_l[:, 0] - j0_l)    # trans = polso - J0(beta)
            verts[m], joints[m] = v_l * M, j_l * M
        return verts, joints