import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from methods.inflora import InfLoRA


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


class Learner(InfLoRA):
    def __init__(self, args):
        super().__init__(args)
        self.use_arbitration = args.get("use_arbitration", True)
        self.use_gmm_delta = args.get("use_gmm_delta", True)
        self.arb_threshold = args.get("arb_threshold", 0.075)
        if self.use_gmm_delta:
            self.arb_threshold = -1e9
        self.use_rp_ridge = args.get("use_rp_ridge", True)
        self.proj_dim = args.get("proj_dim", 10000)
        self.rp_ridge_lambda = args.get("rp_ridge_lambda", 2.0)
        self.proj_matrix = self.feature_gram = self.feature_label_corr = None
        self.num_seen_samples = 0
        self.proj_matrix = self.W_out = None
        self._ref_sum = self._ref_cnt = self.ref_weight = None
        self.misroute_margins = None
        self._pri_curve, self._final_curve = [], []

    def _net(self):
        return self._network.module if isinstance(self._network, nn.DataParallel) else self._network

    def _ref_feature(self, x):
        return self._net().extract_vector(x, task=-1)

    def _pri_logits(self, x):
        return self._net().interface(x)

    def _class_task_idx(self, C, device):
        return (torch.arange(C, device=device) // self.class_num)

    def _mask_logits_by_task(self, logits, task_ids):
        idx = self._class_task_idx(logits.size(1), logits.device)
        masked = logits.clone()
        for i, t in enumerate(task_ids.tolist()):
            masked[i, idx != t] = -float("inf")
        return masked

    @staticmethod
    def _task_score(masked):
        return masked.clamp(min=-1e9).max(dim=1).values

    def _ref_task(self, aud):
        cn = self.class_num
        C = aud.size(1); T = (C + cn - 1) // cn
        ts = aud.new_full((aud.size(0), T), float("-inf"))
        for t in range(T):
            lo, hi = t * cn, min((t + 1) * cn, C)
            ts[:, t] = aud[:, lo:hi].max(dim=1).values
        return ts.argmax(dim=1)

    def incremental_train(self, data_manager):
        super().incremental_train(data_manager)
        self._build_reference(data_manager)

    @torch.no_grad()
    def _build_reference(self, data_manager):
        ds = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes),
                                      source="train", mode="test")
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)
        self._network.eval()
        C = self._total_classes
        if self.use_rp_ridge:
            M, feat_dim = self.proj_dim, 768
            if self.proj_matrix is None:
                g = torch.Generator().manual_seed(0)
                self.proj_matrix = (torch.randn(feat_dim, M, generator=g) / (feat_dim ** 0.5)).to(self._device)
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
        n_seen = 0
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
            n_seen += y.size(0)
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
            logging.info("TIEBREAK reference: cosine-reference n={} classes={}".format(n_seen, C))

        if self.use_gmm_delta:
            self._update_arb_threshold(torch.cat(pri_list), torch.cat(lab_list))

    def _update_arb_threshold(self, logits, labels):
        cur = self._cur_task
        m_global = logits.max(dim=1).values
        m_true = logits[:, self._known_classes:self._total_classes].max(dim=1).values
        t_pri = logits.argmax(dim=1) // self.class_num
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
        if self._cur_task == 0 or not self.use_arbitration or not ready:
            return primary_scores, primary_scores
        t_pri = primary_scores.argmax(dim=1) // self.class_num
        logits = self._mask_logits_by_task(primary_scores, t_pri)
        f = self._ref_feature(x)
        if self.use_rp_ridge:
            aud = torch.relu(f @ self.proj_matrix) @ self.W_out
        else:
            aud = F.normalize(f, dim=1) @ self.ref_weight.t()
        t_ref = self._ref_task(aud)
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
        y_pred, y_pred_with_task, y_true, y_pred_task, y_true_task = [], [], [], [], []
        cn = self.class_num
        d_cor, f_cor, tot = 0, 0, 0
        for _, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device); targets = targets.to(self._device)
            y_true_task.append((targets // cn).cpu())
            primary_scores, logits_final = self._predict(inputs)
            predicts = torch.topk(logits_final, k=self.topk, dim=1, largest=True, sorted=True)[1].view(-1)
            y_pred_task.append((predicts // cn).cpu())
            outputs_with_task = torch.zeros_like(logits_final)[:, :cn]
            for idx, i in enumerate(targets // cn):
                en, be = cn * i, cn * (i + 1)
                outputs_with_task[idx] = logits_final[idx, en:be]
            predicts_with_task = outputs_with_task.argmax(dim=1) + (targets // cn) * cn
            y_pred.append(predicts.cpu().numpy())
            y_pred_with_task.append(predicts_with_task.cpu().numpy())
            y_true.append(targets.cpu().numpy())
            d_cor += int((primary_scores.argmax(1).cpu() == targets.cpu()).sum())
            f_cor += int((predicts.cpu() == targets.cpu()).sum())
            tot += len(targets)
        pri_acc = round(d_cor * 100 / tot, 2)
        final_acc = round(f_cor * 100 / tot, 2)
        self._pri_curve.append(pri_acc)
        self._final_curve.append(final_acc)
        logging.info("InfLoRA top1 curve: {}".format(self._pri_curve))
        logging.info("TIEBREAK top1 curve: {}".format(self._final_curve))
        logging.info("Average Accuracy (InfLoRA): {}".format(round(sum(self._pri_curve) / len(self._pri_curve), 2)))
        logging.info("Average Accuracy (TIEBREAK): {}".format(round(sum(self._final_curve) / len(self._final_curve), 2)))
        logging.info("Final Accuracy (InfLoRA): {}".format(self._pri_curve[-1]))
        logging.info("Final Accuracy (TIEBREAK): {}".format(self._final_curve[-1]))
        return (np.concatenate(y_pred), np.concatenate(y_pred_with_task), np.concatenate(y_true),
                torch.cat(y_pred_task), torch.cat(y_true_task))
