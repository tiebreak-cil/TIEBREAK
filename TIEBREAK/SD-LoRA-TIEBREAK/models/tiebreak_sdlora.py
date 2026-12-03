import logging
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from models.sdlora import Learner as SDLoRALearner

num_workers = 4


def _fit_gmm_threshold(x, iters=400):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    mu = np.quantile(x, [0.25, 0.75]).astype(float)
    sd = np.full(2, x.std() / 2 + 1e-6)
    pi = np.array([0.5, 0.5])
    for _ in range(iters):
        logp = (np.log(pi)[None] - 0.5 * np.log(2 * np.pi * sd[None] ** 2)
                - 0.5 * ((x[:, None] - mu[None]) / sd[None]) ** 2)
        m = logp.max(1, keepdims=True)
        r = np.exp(logp - m); r /= r.sum(1, keepdims=True)
        nk = r.sum(0) + 1e-12
        pi = nk / x.size
        mu = (r * x[:, None]).sum(0) / nk
        sd = np.sqrt((r * (x[:, None] - mu[None]) ** 2).sum(0) / nk) + 1e-6
    o = np.argsort(mu); mu, sd, pi = mu[o], sd[o], pi[o]
    a = 1 / (2 * sd[1] ** 2) - 1 / (2 * sd[0] ** 2)
    b = mu[0] / sd[0] ** 2 - mu[1] / sd[1] ** 2
    c = (mu[1] ** 2 / (2 * sd[1] ** 2) - mu[0] ** 2 / (2 * sd[0] ** 2)
         + np.log((pi[0] * sd[1]) / (pi[1] * sd[0]) + 1e-300))
    if abs(a) < 1e-12:
        return float(-c / b) if abs(b) > 1e-12 else float((mu[0] + mu[1]) / 2)
    disc = b * b - 4 * a * c
    if disc < 0:
        return float((mu[0] + mu[1]) / 2)
    roots = [(-b + s * np.sqrt(disc)) / (2 * a) for s in (-1.0, 1.0)]
    roots = [r_ for r_ in roots if mu[0] <= r_ <= mu[1]]
    return float(roots[0]) if roots else float((mu[0] + mu[1]) / 2)


class Learner(SDLoRALearner):
    def __init__(self, args):
        super().__init__(args)
        self.use_arbitration = args.get("use_arbitration", True)
        self.use_gmm_delta = args.get("use_gmm_delta", True)
        self.arb_threshold = args.get("arb_threshold", 0.075)
        if self.use_gmm_delta:
            self.arb_threshold = -1e9
        self.proj_dim = args.get("proj_dim", 10000)
        self.rp_ridge_lambda = args.get("rp_ridge_lambda", 2.0)
        self.use_rp_ridge = args.get("use_rp_ridge", True)
        self._bs = args.get("batch_size", 64)
        self._frozen_vit = timm.create_model(
            "vit_base_patch16_224_in21k", pretrained=True, num_classes=0).eval()
        from models.sdlora import _tb_ssl_state_dict
        _ssl = _tb_ssl_state_dict()
        if _ssl is not None:
            _sd = self._frozen_vit.state_dict()
            self._frozen_vit.load_state_dict(
                {k: (_ssl[k] if (k in _ssl and _ssl[k].shape == v.shape) else v)
                 for k, v in _sd.items()})
        for p in self._frozen_vit.parameters():
            p.requires_grad_(False)
        self._frozen_ready = False
        self.proj_matrix = self.feature_gram = self.feature_label_corr = None
        self.num_seen_samples = 0
        self.proj_matrix = self.W_out = None
        self._ref_sum = self._ref_cnt = self.ref_weight = None
        self._class_to_task_list = []
        self.class_to_task = None
        self.misroute_margins = None
        self._pri_curve, self._final_curve = [], []

    def _net(self):
        return self._network.module if isinstance(self._network, nn.DataParallel) else self._network

    def _ref_feature(self, x):
        if not self._frozen_ready:
            self._frozen_vit = self._frozen_vit.to(self._device).eval()
            self._frozen_ready = True
        return self._frozen_vit(x)

    def _pri_logits(self, x):
        return self._net().forward(x)["logits"][:, :self._total_classes]

    def _mask_logits_by_task(self, logits, task_ids):
        ct = self.class_to_task.to(logits.device)
        masked = logits.clone()
        for i, t in enumerate(task_ids.tolist()):
            masked[i, ct != t] = -float("inf")
        return masked

    @staticmethod
    def _task_score(masked):
        return masked.clamp(min=-1e9).max(dim=1).values

    def _ref_task(self, ref_scores, ct):
        T = int(ct.max().item()) + 1
        task_score = ref_scores.new_full((ref_scores.size(0), T), float("-inf"))
        for t in range(T):
            m = (ct == t)
            if m.any():
                task_score[:, t] = ref_scores[:, m].max(dim=1).values
        return task_score.argmax(dim=1)

    def incremental_train(self, data_manager):
        self._frozen_vit = self._frozen_vit.cpu()
        self._frozen_ready = False
        torch.cuda.empty_cache()
        super().incremental_train(data_manager)
        self._build_reference(data_manager)
        self._frozen_vit = self._frozen_vit.cpu()
        self._frozen_ready = False
        torch.cuda.empty_cache()

    @torch.no_grad()
    def _build_reference(self, data_manager):
        ds = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes),
                                      source="train", mode="test")
        loader = DataLoader(ds, batch_size=self._bs, shuffle=False, num_workers=num_workers)
        self._net().to(self._device).eval()
        C = self._total_classes
        if self.use_rp_ridge:
            M = self.proj_dim
            if self.proj_matrix is None:
                g = torch.Generator().manual_seed(0)
                self.proj_matrix = (torch.randn(768, M, generator=g) / (768 ** 0.5)).to(self._device)
                self.feature_gram = torch.zeros(M, M, device=self._device)
            if self.feature_label_corr is None:
                self.feature_label_corr = torch.zeros(M, C, device=self._device)
            elif self.feature_label_corr.size(1) < C:
                pad = torch.zeros(M, C - self.feature_label_corr.size(1), device=self._device)
                self.feature_label_corr = torch.cat([self.feature_label_corr, pad], dim=1)
        else:
            if self._ref_sum is None:
                self._ref_sum = torch.zeros(C, 768, device=self._device)
                self._ref_cnt = torch.zeros(C, device=self._device)
            elif self._ref_sum.size(0) < C:
                pad = C - self._ref_sum.size(0)
                self._ref_sum = torch.cat([self._ref_sum, torch.zeros(pad, 768, device=self._device)])
                self._ref_cnt = torch.cat([self._ref_cnt, torch.zeros(pad, device=self._device)])

        pri_list, lab_list = [], []
        for _, x, y in loader:
            x = x.to(self._device); y = y.to(self._device)
            f = self._ref_feature(x)
            if self.use_rp_ridge:
                h = torch.relu(f @ self.proj_matrix)
                self.feature_gram += h.t() @ h
                onehot = torch.zeros(y.size(0), self.feature_label_corr.size(1), device=self._device)
                onehot[torch.arange(y.size(0)), y] = 1.0
                self.feature_label_corr += h.t() @ onehot
                self.num_seen_samples += y.size(0)
            else:
                self._ref_sum.index_add_(0, y, f)
                self._ref_cnt.index_add_(0, y, torch.ones(y.size(0), device=self._device))
            pri_list.append(self._pri_logits(x).cpu())
            lab_list.append(y.cpu())

        if self.use_rp_ridge:
            lam = self.rp_ridge_lambda * self.num_seen_samples
            A = self.feature_gram.clone(); A.diagonal().add_(lam)
            self.proj_matrix = self.proj_matrix
            self.W_out = torch.linalg.solve(A, self.feature_label_corr)
            logging.info("TIEBREAK reference: RP n={} classes={}".format(self.num_seen_samples, C))
        else:
            w = self._ref_sum / self._ref_cnt.clamp(min=1).unsqueeze(1)
            self.ref_weight = F.normalize(w, dim=1)
            logging.info("TIEBREAK reference: cosine-reference classes={}".format(C))

        n_new = self._total_classes - self._known_classes
        self._class_to_task_list.extend([self._cur_task] * n_new)
        self.class_to_task = torch.tensor(self._class_to_task_list, dtype=torch.long)

        if self.use_gmm_delta:
            self._update_arb_threshold(torch.cat(pri_list), torch.cat(lab_list))

    def _update_arb_threshold(self, logits, labels):
        ct = self.class_to_task
        cur = self._cur_task
        true_cols = (ct == cur)
        if true_cols.sum() == 0:
            return
        t_pri = ct[logits.argmax(dim=1)]
        m_global = logits.max(dim=1).values
        m_true = logits[:, true_cols].max(dim=1).values
        wrong = (t_pri != cur)
        if wrong.any():
            W = (m_global[wrong] - m_true[wrong]).detach()
            self.misroute_margins = W if self.misroute_margins is None else torch.cat([self.misroute_margins, W])
        if self.misroute_margins is not None and self.misroute_margins.numel() > 0:
            arb_threshold = _fit_gmm_threshold(self.misroute_margins.numpy())
            if np.isfinite(arb_threshold) and arb_threshold >= 0:
                self.arb_threshold = float(arb_threshold)
                logging.info("[GMM-threshold] arb_threshold={:.4f} (|W|={})".format(self.arb_threshold, self.misroute_margins.numel()))

    @torch.no_grad()
    def _predict(self, x):
        primary_scores = self._pri_logits(x)
        ready = (self.W_out is not None) if self.use_rp_ridge else (self.ref_weight is not None)
        if (self._cur_task == 0 or self.class_to_task is None
                or not self.use_arbitration or not ready):
            return primary_scores, primary_scores
        ct = self.class_to_task.to(x.device)
        t_pri = ct[primary_scores.argmax(dim=1)]
        logits = self._mask_logits_by_task(primary_scores, t_pri)
        f = self._ref_feature(x)
        if self.use_rp_ridge:
            aud = torch.relu(f @ self.proj_matrix) @ self.W_out
        else:
            aud = F.normalize(f, dim=1) @ self.ref_weight.to(x.device).t()
        t_ref = self._ref_task(aud, ct)
        arb_idx = (t_pri != t_ref).nonzero(as_tuple=True)[0]
        if arb_idx.numel() > 0:
            contested = primary_scores[arb_idx]
            S_pri = self._task_score(self._mask_logits_by_task(contested, t_pri[arb_idx]))
            ref_masked = self._mask_logits_by_task(contested, t_ref[arb_idx])
            S_ref = self._task_score(ref_masked)
            use_ref = S_ref > S_pri - self.arb_threshold
            if use_ref.any():
                fix_idx = arb_idx[use_ref]
                logits = logits.clone()
                logits[fix_idx] = ref_masked[use_ref]
        return primary_scores, logits

    def _eval_cnn(self, loader):
        self._network.eval()
        y_pred, y_true = [], []
        d_cor, f_cor, tot = 0, 0, 0
        for _, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            primary_scores, logits_final = self._predict(inputs)
            pred_final = torch.topk(logits_final, k=self.topk, dim=1, largest=True, sorted=True)[1]
            pred_pri = primary_scores.argmax(dim=1)
            y_pred.append(pred_final.cpu().numpy())
            y_true.append(targets.cpu().numpy())
            d_cor += int((pred_pri.cpu() == targets).sum())
            f_cor += int((pred_final[:, 0].cpu() == targets).sum())
            tot += len(targets)
        pri_acc = round(d_cor * 100 / tot, 2)
        final_acc = round(f_cor * 100 / tot, 2)
        self._pri_curve.append(pri_acc)
        self._final_curve.append(final_acc)
        logging.info("SDLoRA top1 curve: {}".format(self._pri_curve))
        logging.info("TIEBREAK top1 curve: {}".format(self._final_curve))
        logging.info("Average Accuracy (SDLoRA): {}".format(round(sum(self._pri_curve) / len(self._pri_curve), 2)))
        logging.info("Average Accuracy (TIEBREAK): {}".format(round(sum(self._final_curve) / len(self._final_curve), 2)))
        logging.info("Final Accuracy (SDLoRA): {}".format(self._pri_curve[-1]))
        logging.info("Final Accuracy (TIEBREAK): {}".format(self._final_curve[-1]))
        return np.concatenate(y_pred), np.concatenate(y_true)
