"""Minimal synthetic forward/backward verification for the PAEFF model."""

import torch
import torch.nn.functional as F

from paeff import AMAMixup, PAEFF, PBDAScheduler, pbda_domain_loss


def verify_configuration(name: str, eeg_shape, fnirs_shape, num_classes: int, num_subjects: int) -> None:
    eeg = torch.randn(*eeg_shape)
    fnirs = torch.randn(*fnirs_shape)
    labels = torch.randint(0, num_classes, (eeg_shape[0],))
    subjects = torch.randint(0, num_subjects, (eeg_shape[0],))

    # Inference model (without training-only PBDA heads)
    infer_model = PAEFF(
        eeg_channels=eeg_shape[1],
        fnirs_channels=fnirs_shape[1],
        eeg_time=eeg_shape[2],
        fnirs_time=fnirs_shape[2],
        num_classes=num_classes,
        num_subjects=None,
    ).eval()
    n_params = sum(p.numel() for p in infer_model.parameters())
    with torch.no_grad():
        logits = infer_model(eeg, fnirs)
    assert logits.shape == (eeg_shape[0], num_classes)

    # Training step with AMA-Mixup + PBDA
    train_model = PAEFF(
        eeg_channels=eeg_shape[1],
        fnirs_channels=fnirs_shape[1],
        eeg_time=eeg_shape[2],
        fnirs_time=fnirs_shape[2],
        num_classes=num_classes,
        num_subjects=num_subjects,
    ).train()
    scheduler = PBDAScheduler(total_epochs=20, alpha_max=0.25, lambda_dom_target=0.04)
    ama = AMAMixup(cross_subject_ratio=0.85)
    alpha, lam_dom = scheduler.step(epoch=10)
    conf = torch.full((eeg_shape[0],), 0.5)
    idx_e, idx_f, lam_y, lam_e, lam_f = ama.sample(
        labels, subjects, conf, train_model.get_branch_weights().detach(), epoch=10, total_epochs=20
    )

    out = train_model(eeg, fnirs, alpha=alpha, return_aux=True, mix_params=(idx_e, idx_f, lam_e, lam_f))
    task_loss = (
        lam_y * F.cross_entropy(out["logits"], labels, reduction="none")
        + (1.0 - lam_y) * F.cross_entropy(out["logits"], labels[idx_e], reduction="none")
    ).mean()
    dom_loss = pbda_domain_loss(out["dom_preds"], subjects, mix_info=(idx_e, idx_f, lam_y, lam_e, lam_f))
    total_loss = task_loss + lam_dom * dom_loss
    total_loss.backward()

    print(
        f"[{name}] OK | params={n_params / 1e6:.3f}M | logits={tuple(logits.shape)} | "
        f"alpha={alpha:.4f} | total_loss={total_loss.item():.4f}"
    )


if __name__ == "__main__":
    verify_configuration("ZBra (2-EEG / 24-fNIRS)", (4, 2, 2500), (4, 24, 250), num_classes=2, num_subjects=19)
    verify_configuration("Whole-Head (32-EEG / 72-fNIRS)", (4, 32, 2500), (4, 72, 50), num_classes=2, num_subjects=9)
