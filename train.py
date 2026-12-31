import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from eval import evaluate_hamer
from models.hamer_adapter import MANOPTH_TIPS, TIP_POS
from utils.mano_gt import ManoGT


def set_seed(seed=0):
    # impostazione degli stessi seed così i risultati sono il più possibile ripetibili
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_trainable_params(model, trainable_blocks="all", adversarial=False):
    """
    Scelta di quali parti del modello aggiornare durante il fine-tuning.

    La mano_head viene sempre allenata. Per il backbone si può scegliere se
    allenare tutto, solo gli ultimi blocchi oppure niente.
    """
    # Prima si congela tutto, poi si riatttivano soltanto i parametri di interesse
    for p in model.parameters():
        p.requires_grad = False

    # La testa che predice i parametri della mano viene sempre aggiornata
    for p in model.mano_head.parameters():
        p.requires_grad = True

    # Scelta di quanta parte del backbone Vision Transformer allenare.
    if trainable_blocks == "all":
        for p in model.backbone.parameters():
            p.requires_grad = True

    elif isinstance(trainable_blocks, int) and trainable_blocks > 0:
        if not hasattr(model.backbone, "blocks"):
            raise AttributeError(
                "model.backbone non ha l'attributo 'blocks': controlla l'architettura."
            )

        # sblocco degli ultimi N blocchi del transformer.
        for block in model.backbone.blocks[-trainable_blocks:]:
            for p in block.parameters():
                p.requires_grad = True

        # Se c'è una normalizzazione finale, si allena anche quella.
        if hasattr(model.backbone, "last_norm"):
            for p in model.backbone.last_norm.parameters():
                p.requires_grad = True

    elif trainable_blocks in (0, None):
        # In questo caso il backbone resta congelato e si allena solo la mano_head.
        pass

    else:
        raise ValueError(f"trainable_blocks non valido: {trainable_blocks!r}")

    # Il discriminatore viene sbloccato solo se si usa la parte avversariale.
    if adversarial and hasattr(model, "discriminator"):
        for p in model.discriminator.parameters():
            p.requires_grad = True

    trainable_names = [
        name for name, p in model.named_parameters() if p.requires_grad
    ]
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())

    print(
        f"[fine-tuning] parametri addestrabili: {n_train:,} / {n_total:,} "
        f"({100.0 * n_train / n_total:.2f}%) | trainable_blocks={trainable_blocks}"
    )
    return trainable_names


def set_train_mode(model, trainable_blocks="all"):
    # modello in modalità training.
    model.train()

    # Questi moduli non vengono aggiornati in questa fase.
    if hasattr(model, "mano"):
        model.mano.eval()
    if hasattr(model, "discriminator"):
        model.discriminator.eval()

    # Se il backbone è congelato o allenato solo in parte, si gestisce separatamente
    # la modalità dei blocchi per evitare di aggiornare quelli che lasciati fermi.
    if isinstance(trainable_blocks, int):
        model.backbone.eval()

        if trainable_blocks > 0 and hasattr(model.backbone, "blocks"):
            for block in model.backbone.blocks[-trainable_blocks:]:
                block.train()

            if hasattr(model.backbone, "last_norm"):
                model.backbone.last_norm.train()

    elif trainable_blocks is None:
        model.backbone.eval()


def compute_hamer_loss(out, batch, loss_w, img_size=256.0):
    """
    Calcolo delle loss confrontando le predizioni di HaMeR con le annotazioni
    presenti nel batch. Alla fine si combinano usando i pesi passati in loss_w.
    """
    from hamer.utils.geometry import aa_to_rotmat

    device = out["pred_keypoints_3d"].device

    pred_verts = out["pred_vertices"].float()
    pred_j3d = out["pred_keypoints_3d"].float().clone()

    # Per le cinque punte vengono usati i vertici MANO corrispondenti, invece dei keypoint
    # prodotti direttamente da HaMeR.
    pred_j3d[:, TIP_POS] = pred_verts[:, MANOPTH_TIPS]

    # Loss 3D: sia predizioni che ground truth rispetto al polso.
    gt_j3d = batch["joints_3d"].to(device, non_blocking=True).float()
    pred_j3d_rel = pred_j3d - pred_j3d[:, :1]
    gt_j3d_rel = gt_j3d - gt_j3d[:, :1]
    loss_kp3d = F.l1_loss(pred_j3d_rel, gt_j3d_rel)

    # Loss 2D: le coordinate delle annotazioni sono in pixel, quindi si normalizzano
    # nello stesso intervallo usato dall'output di HaMeR.
    pred_j2d = out["pred_keypoints_2d"].float()
    gt_j2d = batch["joints_2d"].to(device, non_blocking=True).float() / img_size - 0.5
    loss_kp2d = F.l1_loss(pred_j2d, gt_j2d)

    # Le pose MANO sono salvate come axis-angle: si trasformano in matrici 3x3
    # per poterle confrontare con le matrici restituite dal modello.
    gt_pose_aa = batch["mano_pose"].to(device, non_blocking=True).float()
    B = gt_pose_aa.shape[0]
    gt_rotmat = aa_to_rotmat(gt_pose_aa.reshape(-1, 3)).reshape(B, 16, 3, 3)
    gt_orient = gt_rotmat[:, :1]
    gt_hand = gt_rotmat[:, 1:]

    pred_params = out["pred_mano_params"]
    pred_orient = pred_params["global_orient"].float()
    pred_hand = pred_params["hand_pose"].float()

    loss_orient = F.mse_loss(pred_orient, gt_orient)
    loss_pose = F.mse_loss(pred_hand, gt_hand)

    # Confronto dei coefficienti beta, che descrivono la forma della mano.
    gt_betas = batch["mano_betas"].to(device, non_blocking=True).float()
    pred_betas = pred_params["betas"].float()
    loss_betas = F.mse_loss(pred_betas, gt_betas)

    # Ogni componente contribuisce alla loss totale secondo il peso scelto.
    total = (
        loss_w.get("kp3d", 0.0) * loss_kp3d
        + loss_w.get("kp2d", 0.0) * loss_kp2d
        + loss_w.get("orient", 0.0) * loss_orient
        + loss_w.get("pose", 0.0) * loss_pose
        + loss_w.get("betas", 0.0) * loss_betas
    )

    # Salvataggio dei numeri normali per poterli stampare e registrare nei log.
    stats = {
        "total": float(total.detach().item()),
        "kp3d": float(loss_kp3d.detach().item()),
        "kp2d": float(loss_kp2d.detach().item()),
        "orient": float(loss_orient.detach().item()),
        "pose": float(loss_pose.detach().item()),
        "betas": float(loss_betas.detach().item()),
    }
    return total, stats


def build_val_loader(val_ds, batch_size=32, val_stride=4, num_workers=2):
    # Per la validation si prende un campione ogni val_stride, così è più veloce.
    if val_stride > 1:
        indices = list(range(0, len(val_ds), val_stride))
        ds = Subset(val_ds, indices)
    else:
        ds = val_ds

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def _extract_metric(res, select_metric):
    # Dal dizionario delle metriche si sceglie quella indicata nella configurazione.
    prefix, key = select_metric.split("/", 1)

    if prefix.endswith("_right"):
        part = "right"
    elif prefix.endswith("_left"):
        part = "left"
    else:
        part = "all"

    return float(res[part][key])


def _is_better(value, best_value, select_metric):
    # Per le AUC un valore più alto è migliore; per le altre metriche è meglio
    # un valore più basso.
    if best_value is None:
        return True

    if "AUC" in select_metric.upper():
        return value > best_value

    return value < best_value


def _extract_state_dict(model, trainable_names=None):
    # Se richiesto, nel checkpoint si tengono solo i parametri che si stanno allenando.
    sd = model.state_dict()

    if trainable_names is None:
        return {k: v.detach().cpu() for k, v in sd.items()}

    allowed = set(trainable_names)
    return {
        k: v.detach().cpu()
        for k, v in sd.items()
        if k in allowed
    }


def save_checkpoint(
    path,
    step,
    epoch,
    model,
    optimizer,
    scheduler,
    scaler,
    best_metric,
    history,
    cfg,
    trainable_names=None,
    save_optim=True,
):
    # creazione della cartella di destinazione se non esiste.
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    payload = {
        "step": step,
        "epoch": epoch,
        "model_state_dict": _extract_state_dict(model, trainable_names),
        "trainable_only": trainable_names is not None,
        "best_metric": best_metric,
        "history": history,
        "cfg": cfg,
    }

    # Per riprendere il training si salva anche optimizer, scheduler e scaler.
    if save_optim:
        payload["optimizer_state_dict"] = optimizer.state_dict()
        payload["scheduler_state_dict"] = scheduler.state_dict()

        if scaler is not None:
            payload["scaler_state_dict"] = scaler.state_dict()
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_finetuned(model, ckpt_path, device="cuda"):
    # Si caricano i pesi del fine-tuning dentro il modello HaMeR già inizializzato.
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    state = (
        ckpt["model_state_dict"]
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt
        else ckpt
    )
    trainable_only = (
        bool(ckpt.get("trainable_only", False))
        if isinstance(ckpt, dict)
        else False
    )

    incompatible = model.load_state_dict(state, strict=False)

    if incompatible.unexpected_keys:
        print(
            f"[warning] chiavi inattese nel checkpoint: "
            f"{incompatible.unexpected_keys[:10]}"
        )

    if not trainable_only and incompatible.missing_keys:
        print(
            f"[warning] chiavi mancanti nel checkpoint: "
            f"{incompatible.missing_keys[:10]}"
        )

    step = ckpt.get("step", "?") if isinstance(ckpt, dict) else "?"
    best = ckpt.get("best_metric", "?") if isinstance(ckpt, dict) else "?"

    print(
        f"[load_finetuned] caricato {ckpt_path} "
        f"(step={step}, best={best}, trainable_only={trainable_only})"
    )
    return model.to(device).eval()


def train_hamer(model, loaders, cfg, run=None, mano_dir=None):
    """
    Esegue il fine-tuning di HaMeR su DexYCB.

    Il training procede per step, esegue validation a intervalli regolari e
    salva sia il checkpoint migliore sia quello da cui poter riprendere.
    """
    # Legge la configurazione e si impostano i valori predefiniti.
    device = cfg.get(
        "device",
        "cuda" if torch.cuda.is_available() else "cpu",
    )
    mano_dir = mano_dir or cfg.get("mano_dir")

    if mano_dir is None:
        raise ValueError(
            "Serve mano_dir (passato come argomento o in cfg['mano_dir']) per ManoGT."
        )

    seed = int(cfg.get("seed", 0))
    num_steps = int(cfg.get("num_steps", 10_000))
    lr = float(cfg.get("lr", 1e-5))
    head_lr = lr * float(cfg.get("head_lr_mult", 1.0))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    loss_w = cfg.get(
        "loss_w",
        dict(kp3d=0.05, kp2d=0.01, orient=0.001, pose=0.001, betas=0.0005),
    )
    trainable_blocks = cfg.get("trainable_blocks", "all")
    adversarial = bool(cfg.get("adversarial", False))
    use_amp = bool(cfg.get("amp", True)) and device.startswith("cuda")
    amp_dtype_str = cfg.get("amp_dtype", "bfloat16")
    amp_dtype = torch.bfloat16 if amp_dtype_str == "bfloat16" else torch.float16
    grad_clip = cfg.get("grad_clip", 1.0)
    log_every = int(cfg.get("log_every", 50))
    val_every = int(cfg.get("val_every", 500))
    val_stride = int(cfg.get("val_stride", 4))
    val_bs = int(cfg.get("val_batch_size", 32))
    select_metric = cfg.get("select_metric", "val/RRJ")
    ckpt_dir = cfg.get("ckpt_dir", "checkpoints/p2b_hamer_finetune")
    save_trainable_only = bool(cfg.get("save_trainable_only", True))

    # preparazione dei percorsi dei file da usare durante il training.
    os.makedirs(ckpt_dir, exist_ok=True)
    best_path = os.path.join(ckpt_dir, "best.pt")
    last_path = os.path.join(ckpt_dir, "last.pt")
    history_path = os.path.join(ckpt_dir, "history.json")

    # Preparazione del modello, parametri allenabili, dataset e modello MANO per la valutazione.
    set_seed(seed)
    model = model.to(device)
    trainable_names = configure_trainable_params(
        model, trainable_blocks, adversarial=adversarial
    )
    save_names = trainable_names if save_trainable_only else None

    train_ds = loaders["train"].dataset
    if getattr(train_ds, "augment", None) is None:
        print(
            "[warning] loaders['train'].dataset.augment è None "
            "(nessuna augmentation attiva)"
        )

    gt_mano = ManoGT(mano_dir, device=device)
    val_loader = build_val_loader(
        loaders["val"].dataset,
        batch_size=val_bs,
        val_stride=val_stride,
    )

    # Creazione dei gruppi separati: backbone e mano_head possono avere learning rate diversi.
    backbone_params = [
        p for p in model.backbone.parameters() if p.requires_grad
    ]
    head_params = [
        p for p in model.mano_head.parameters() if p.requires_grad
    ]

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr})

    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=weight_decay,
    )

    # Il learning rate diminuisce seguendo una curva coseno durante il training.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_steps,
    )

    # Lo scaler serve quando uso float16; con bfloat16 non è necessario.
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    # Valori iniziali nel caso in cui non ci sia un checkpoint da riprendere.
    start_step = 0
    epoch = 0
    best_metric = None
    history = {"train": [], "val": []}

    # Se si trova last.pt riprendo pesi e stato dell'ottimizzazione da lì.
    if os.path.exists(last_path):
        print(f"[resume] trovato {last_path}: riprendo il training...")
        ckpt = torch.load(last_path, map_location=device, weights_only=False)

        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        if scaler is not None and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])

        start_step = int(ckpt["step"])
        epoch = int(ckpt.get("epoch", 0))
        best_metric = ckpt.get("best_metric", None)
        history = ckpt.get("history", history)

        print(
            f"[resume] riparto dallo step {start_step}/{num_steps} "
            f"| best {select_metric}={best_metric}"
        )

    else:
        # Prima di allenare il modello si misurano le prestazioni di HaMeR originali.
        print(
            f"[step 0] valutazione baseline pre-addestrata "
            f"(val_stride={val_stride})..."
        )
        res0 = evaluate_hamer(
            model,
            val_loader,
            gt_mano,
            device,
            run=None,
            prefix="val",
            method="lstsq",
        )
        val0 = _extract_metric(res0, select_metric)
        best_metric = val0
        history["val"].append({"step": 0, "metrics": res0})
        _print_val(0, res0)

        if run is not None:
            run.log(_flatten_val_metrics(res0, "val"), step=0)

        # Salvataggio del modello iniziale come best
        save_checkpoint(
            best_path,
            0,
            0,
            model,
            optimizer,
            scheduler,
            scaler,
            best_metric,
            history,
            cfg,
            trainable_names=save_names,
            save_optim=False,
        )

    # Creazione di un iteratore del training set; quando finisce si ricomincia dal primo batch.
    train_iter = iter(loaders["train"])
    running = {}
    running_n = 0
    t0 = time.perf_counter()

    set_train_mode(model, trainable_blocks)

    # Ogni iterazione del ciclo corrisponde a uno step di ottimizzazione.
    for step in range(start_step + 1, num_steps + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            epoch += 1
            train_iter = iter(loaders["train"])
            batch = next(train_iter)

        img = batch["img"].to(device, non_blocking=True)

        # Azzero i gradienti prima di calcolare quelli del batch corrente.
        optimizer.zero_grad(set_to_none=True)

        # Il forward può usare precisione mista per ridurre tempi e memoria GPU.
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model({"img": img})

        # Calcolo della loss fuori da autocast, in float32, per avere più stabilità.
        loss, stats = compute_hamer_loss(out, batch, loss_w)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Loss non finita allo step {step}: {stats}")

        # Backpropagation, clipping dei gradienti e aggiornamento dei pesi.
        if scaler is not None:
            scaler.scale(loss).backward()

            if grad_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    grad_clip,
                )

            scaler.step(optimizer)
            scaler.update()

        else:
            loss.backward()

            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    grad_clip,
                )

            optimizer.step()

        # Aggiornamento del learning rate dopo ogni step.
        scheduler.step()

        # Accumulo delle loss per calcolarne la media al prossimo log.
        for k, v in stats.items():
            running[k] = running.get(k, 0.0) + v
        running_n += 1

        # Stampa e registrazione delle medie ogni log_every step.
        if step % log_every == 0 or step == num_steps:
            avg = {k: v / running_n for k, v in running.items()}
            elapsed = time.perf_counter() - t0
            cur_lr = optimizer.param_groups[0]["lr"]

            print(
                f"step {step:5d}/{num_steps} (ep {epoch}) | lr {cur_lr:.2e} | "
                f"loss {avg['total']:.4f} [kp3d {avg['kp3d']:.4f}, "
                f"kp2d {avg['kp2d']:.4f}, ori {avg['orient']:.4f}, "
                f"pose {avg['pose']:.4f}, beta {avg['betas']:.4f}] | "
                f"{elapsed:.1f} s",
                flush=True,
            )

            history["train"].append(
                {"step": step, "epoch": epoch, "lr": cur_lr, **avg}
            )

            if run is not None:
                log_dict = {f"train/{k}": v for k, v in avg.items()}
                log_dict["train/lr"] = cur_lr
                run.log(log_dict, step=step)

            running, running_n = {}, 0
            t0 = time.perf_counter()

        # Ogni val_every step controlla le prestazioni sul validation set.
        if step % val_every == 0 or step == num_steps:
            res = evaluate_hamer(
                model,
                val_loader,
                gt_mano,
                device,
                run=None,
                prefix="val",
                method="lstsq",
            )
            cur_metric = _extract_metric(res, select_metric)
            history["val"].append(
                {"step": step, "epoch": epoch, "metrics": res}
            )
            _print_val(step, res)

            if run is not None:
                run.log(_flatten_val_metrics(res, "val"), step=step)

            # Aggiornamento del best.pt solo se la metrica scelta è migliorata.
            if _is_better(cur_metric, best_metric, select_metric):
                best_metric = cur_metric
                save_checkpoint(
                    best_path,
                    step,
                    epoch,
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    best_metric,
                    history,
                    cfg,
                    trainable_names=save_names,
                    save_optim=False,
                )
                print(
                    f"  --> NUOVO BEST {select_metric} = {best_metric:.3f} "
                    f"(salvato {best_path})"
                )

            # last.pt viene invece aggiornato sempre, per poter riprendere.
            save_checkpoint(
                last_path,
                step,
                epoch,
                model,
                optimizer,
                scheduler,
                scaler,
                best_metric,
                history,
                cfg,
                trainable_names=save_names,
                save_optim=True,
            )

            # Aggiornamento anche del file con lo storico delle metriche.
            with open(history_path, "w") as f:
                json.dump(history, f, indent=2)

            # La valutazione lascia il modello in eval: si torna in train.
            set_train_mode(model, trainable_blocks)
            t0 = time.perf_counter()

    print(
        f"[fine-tuning completato] best {select_metric} = "
        f"{best_metric:.3f} | ckpt: {best_path}"
    )
    return best_path


def _print_val(step, res):
    # Stampa delle metriche per tutte le mani, per la destra e per la sinistra.
    for part in ("all", "right", "left"):
        if part not in res:
            continue

        r = res[part]
        print(
            f"  [val step {step:5d} | {part:5s}] "
            f"MPJPE {r['MPJPE']:6.2f} | RRJ {r['RRJ']:5.2f} | "
            f"PAJ {r['PAJ']:5.2f} | AUCJ_PA {r['AUCJ_PA']:.3f} | "
            f"MPVPE {r['MPVPE']:6.2f} | PAV {r['PAV']:5.2f}",
            flush=True,
        )


def _flatten_val_metrics(res, prefix="val"):
    # Rende piatto il dizionario delle metriche per registrarlo facilmente su W&B.
    flat = {}

    for part, r in res.items():
        p = prefix if part == "all" else f"{prefix}_{part}"

        for k, v in r.items():
            flat[f"{p}/{k}"] = v

    return flat
