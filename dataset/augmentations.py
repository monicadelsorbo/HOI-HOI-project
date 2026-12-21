"""Data augmentation per DexYCBSubset (si usa solo nel dataset di training).

L'oggetto HandAugment viene passato a DexYCBSubset(augment=...) e deve offrire:
  sample_params() -> dict con "scale", "shift", "rot", "flip"  (augmentation geometriche)
  photometric(img) -> img                                     (augmentation di colore, sul crop)
"""

import torch
from torchvision.transforms import v2

class HandAugment:
    def __init__(self, brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05,
                 blur_p=0.5, blur_kernel=9, blur_sigma=(0.1, 1.5), 
                 scale_f=0.3, shift_f=0.05,
                 rot_f=30.0, rot_p=0.6,
                 erase_p=0.0, erase_scale=(0.02, 0.08), erase_ratio=(0.3, 3.3), erase_value=(124, 116, 104)):
        # Color jitter: a ogni chiamata estrae 4 fattori casuali per luminosita', contrasto,
        # saturazione e tinta e li applica in ordine casuale. Hue piccola (0.05 = +-18 gradi) per non cambiare colore agli oggetti.
        self.color = v2.ColorJitter(brightness=brightness, contrast=contrast,
                                    saturation=saturation, hue=hue)

        # Gaussian blur applicato con probabilita' blur_p; sigma estratto in blur_sigma a ogni chiamata.
        # Ogni pixel viene sostituito con una media pesata dei pixel in una finestra 9×9 attorno a lui. I pesi seguono una gaussiana: il pixel centrale pesa di più, quelli lontani sempre meno. A ogni chiamata σ viene estratto tra 0,1 e 1,5.
        # Nota: kernel_size deve essere dispari, così la finestra ha un pixel centrale;
        self.blur = v2.RandomApply(
            [v2.GaussianBlur(kernel_size=blur_kernel, sigma=blur_sigma)], p=blur_p)

        # Jitter della box: scala in [1 - scale_f, 1 + scale_f], spostamento del centro
        # fino a +-shift_f volte il lato della box (valori 0 = nessun jitter).
        self.scale_f = scale_f
        self.shift_f = shift_f

        # Rotazione nel piano: angolo rot_f * clip(N(0,1), -2, 2) gradi, applicata con probabilita' rot_p.
        self.rot_f = rot_f
        self.rot_p = rot_p

        # Random Erasing (occlusione sintetica, Zhong et al. AAAI 2020): con probabilita' erase_p copre
        # un rettangolo di area casuale in erase_scale (frazione del crop) e proporzioni in erase_ratio,
        # riempito con il colore medio di ImageNet (dopo la normalizzazione vale 0). erase_p=0 -> spenta.
        self.erase = v2.RandomErasing(p=erase_p, scale=erase_scale, ratio=erase_ratio,
                                      value=list(erase_value))

    def sample_params(self):
        """Parametri geometrici: jitter della box (scala e spostamento) e rotazione nel piano, come HaMeR.

        Returns:
            dict: "scale" (fattore del lato della box), "shift" (spostamento del centro in frazioni
                del lato), "rot" (gradi, 0 nel 40% dei casi), "flip" (sempre False: il flip lo decide
                solo il lato della mano, nel dataset).
        """
        # 3 numeri da N(0,1) con il generatore di PyTorch, tagliati in [-1, 1].
        z = torch.randn(3).clamp(-1.0, 1.0)
        scale = 1.0 + self.scale_f * float(z[0])
        shift = (self.shift_f * float(z[1]), self.shift_f * float(z[2]))

        rot = 0.0
        if float(torch.rand(1)) < self.rot_p:                    # applicata nel 60% dei casi
            rot = self.rot_f * float(torch.randn(1).clamp(-2.0, 2.0))

        return {"scale": scale, "shift": shift, "rot": rot, "flip": False}

    def photometric(self, img):
        """Augmentation di colore sul crop.

        Args:
            img (np.ndarray): crop RGB (H, W, 3) uint8, prima della normalizzazione ImageNet.
        Returns:
            np.ndarray: crop (H, W, 3) uint8 modificato.
        """
        # Le trasformazioni di torchvision vogliono un tensore (C, H, W): permute sposta i canali davanti.
        x = torch.from_numpy(img).permute(2, 0, 1)
        x = self.color(x)
        x = self.blur(x)
        x = self.erase(x)                     # dopo colore e blur: il rettangolo resta grigio neutro
        # Torna al formato (H, W, C) di NumPy che il dataset si aspetta.
        return x.permute(1, 2, 0).numpy()
