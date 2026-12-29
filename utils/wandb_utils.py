"""Run di Weights & Biases: configurazione dell'esperimento e ripresa dopo un'interruzione di Colab."""
import os

import wandb


def init_run(config, project, entity=None, name=None, group=None, job_type=None,
             resume_dir=None, mode=None, tags=None):
    """Crea (o riprende) un run W&B.

    Args:
        config (dict): iperparametri e informazioni del run (es. commit del codice).
        project, entity (str): progetto W&B e team (None = account personale).
        name, group, job_type (str): nome del run, gruppo (es. "part2") e tipo ("train" / "eval").
        resume_dir (str): se indicato, l'id del run si salva in resume_dir/wandb_run_id.txt; se il file
            esiste gia' (training interrotto), si riprende lo stesso run invece di crearne uno nuovo.
        mode (str): None = online; "disabled" = nessun log (per i test).
        tags (list): etichette del run.
    """
    run_id = None
    if resume_dir is not None:
        os.makedirs(resume_dir, exist_ok=True)
        id_file = os.path.join(resume_dir, "wandb_run_id.txt")
        if os.path.exists(id_file):
            with open(id_file) as f:
                run_id = f.read().strip()                         # stesso run del training interrotto
        else:
            run_id = wandb.util.generate_id()
            with open(id_file, "w") as f:
                f.write(run_id)
    return wandb.init(project=project, entity=entity, name=name, group=group, job_type=job_type,
                      config=config, id=run_id, resume="allow" if run_id else None, mode=mode, tags=tags)