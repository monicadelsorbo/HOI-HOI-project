"""Data augmentation per DexYCBSubset (si usa solo nel dataset di training).

L'oggetto HandAugment viene passato a DexYCBSubset(augment=...) e deve offrire:
  sample_params() -> dict con "scale", "shift", "rot", "flip"  (augmentation geometriche)
  photometric(img) -> img                                     (augmentation di colore, sul crop)
"""

import torch
from torchvision.transforms import v2

class HandAugment:
    def __init__(self, brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05,
                 blur_p=0.5, blur_kernel=9, blur_sigma=(0.1, 1.5)):
        # Color jitter: a ogni chiamata estrae fattori casuali per luminosita', contrasto,
        # saturazione e tinta. Hue piccola (0.05 = +-18 gradi) per non cambiare colore agli oggetti.
        self.color = v2.ColorJitter(brightness=brightness, contrast=contrast,
                                    saturation=saturation, hue=hue)
        # Gaussian blur applicato con probabilita' blur_p; sigma estratto in blur_sigma a ogni chiamata.
        self.blur = v2.RandomApply(
            [v2.GaussianBlur(kernel_size=blur_kernel, sigma=blur_sigma)], p=blur_p)

    def sample_params(self):
        """Parametri geometrici. Passo 1: valori neutri, nessuna modifica della geometria."""
        return {"scale": 1.0, "shift": (0.0, 0.0), "rot": 0.0, "flip": False}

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
        # Torna al formato (H, W, C) di NumPy che il dataset si aspetta.
        return x.permute(1, 2, 0).numpy()
