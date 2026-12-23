"""Costruzione di dataset e DataLoader DexYCB, condivisa da train.py ed eval.py."""

import torch
from torch.utils.data import DataLoader

from dataset.dexycb_dataset import DexYCBSubset


def build_dataloaders(mano_dir, dataset_dir="data/raw/dex-ycb",
                      split_file="dataset/splits/split_s01_seed0.json",
                      batch_size=8, num_workers=2, train_stride=1, augment=None,
                      contact_file=None, tau_mm=5.0, min_joints_in_image=1):
    """Crea i DataLoader di train, validation e test.

    Args:
        mano_dir (str): cartella con MANO_RIGHT.pkl e MANO_LEFT.pkl.
        dataset_dir (str): cartella con le sequenze DexYCB.
        split_file (str): json con le scene di train/val/test.
        batch_size (int): campioni per batch (8 come HaMeR).
        num_workers (int): processi che caricano i dati in parallelo.
        train_stride (int): tiene un frame ogni train_stride nel train (val e test tutti i frame).
        augment: oggetto di augmentation, usato solo nel train (None = nessuna).
        contact_file (str): .npz delle distanze mano-oggetto; None = nessuna etichetta di contatto.
        tau_mm (float): soglia di contatto in mm.
        min_joints_in_image: minimo numero di joint 2D dentro l'immagine per tenere un frame (vedi DexYCBSubset)

    Returns:
        dict: {"train": DataLoader, "val": DataLoader, "test": DataLoader}.
    """
    pin = torch.cuda.is_available()
    ct = dict(contact_file=contact_file, tau_mm=tau_mm, min_joints_in_image=min_joints_in_image)   # uguale per i tre split
    datasets = {
        "train": DexYCBSubset(dataset_dir, split_file, mano_dir, split="train",
                              frame_stride=train_stride, augment=augment, **ct),
        "val": DexYCBSubset(dataset_dir, split_file, mano_dir, split="val", **ct),
        "test": DexYCBSubset(dataset_dir, split_file, mano_dir, split="test", **ct),
    }
    return {
        # Train: mescolato a ogni epoca, ultimo batch incompleto scartato.
        "train": DataLoader(datasets["train"], batch_size=batch_size, shuffle=True,
                            num_workers=num_workers, pin_memory=pin, drop_last=True),
        # Val e test: ordine fisso e tutti i campioni, cosi' le metriche sono riproducibili.
        "val": DataLoader(datasets["val"], batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=pin),
        "test": DataLoader(datasets["test"], batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=pin),
    }
