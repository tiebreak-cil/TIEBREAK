import logging
import os
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from utils.inc_net import TiebreakDualPromptNet
from models.base import BaseLearner
from utils.toolkit import tensor2numpy

num_workers = 8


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
        r = np.exp(logp - m)
        r /= r.sum(1, keepdims=True)
        nk = r.sum(0) + 1e-12
        pi = nk / x.size
        mu = (r * x[:, None]).sum(0) / nk
        sd = np.sqrt((r * (x[:, None] - mu[None]) ** 2).sum(0) / nk) + 1e-6
    o = np.argsort(mu)
    mu, sd, pi = mu[o], sd[o], pi[o]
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


class Learner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)

        self._network = TiebreakDualPromptNet(args, True)

        self.batch_size = args["batch_size"]
        self.init_lr = args["init_lr"]
        self.weight_decay = args["weight_decay"] if args["weight_decay"] is not None else 0.0005
        self.min_lr = args["min_lr"] if args["min_lr"] is not None else 1e-8
        self.args = args
        self.init_cls = args["init_cls"]
        self.inc = args["increment"]

        if self.args["freeze"]:
            for p in self._network.original_backbone.parameters():
                p.requires_grad = False
            for n, p in self._network.backbone.named_parameters():
                if n.startswith(tuple(self.args["freeze"])):
                    p.requires_grad = False

        total_params = sum(p.numel() for p in self._network.backbone.parameters())
        logging.info(f'{total_params:,} model total parameters.')
        total_trainable_params = sum(p.numel() for p in self._network.backbone.parameters() if p.requires_grad)
        logging.info(f'{total_trainable_params:,} model training parameters.')

        if total_params != total_trainable_params:
            for name, param in self._network.backbone.named_parameters():
                if param.requires_grad:
                    logging.info("{}: {}".format(name, param.numel()))

        self.use_arbitration = args.get("use_arbitration", True)
        self.log_arb_stats = args.get("log_arb_stats", True)
        self.use_rp_ridge = args.get("use_rp_ridge", True)
        self.proj_dim = args.get("proj_dim", 10000)
        self.rp_ridge_lambda = args.get("rp_ridge_lambda", 2.0)
        self.proj_matrix = None
        self.feature_gram = None
        self.feature_label_corr = None
        self.num_seen_samples = 0
        self.use_gmm_delta = args.get("use_gmm_delta", True)
        self.misroute_margins = None

    def after_task(self):
        self._known_classes = self._total_classes

    def incremental_train(self, data_manager):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        self._network._cur_task = self._cur_task
        logging.info("Learning on {}-{}".format(self._known_classes, self._total_classes))

        train_dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source="train", mode="train")
        self.train_dataset = train_dataset
        self.data_manager = data_manager
        self.train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=num_workers)
        test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test")
        self.test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=num_workers)

        self.train_dataset_for_protonet = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source="train", mode="test")
        self.train_loader_for_protonet = DataLoader(self.train_dataset_for_protonet, batch_size=self.batch_size, shuffle=True, num_workers=num_workers)

        if len(self._multiple_gpus) > 1:
            print('Multiple GPUs')
            self._network = nn.DataParallel(self._network, self._multiple_gpus)
        self._train(self.train_loader, self.test_loader)
        if len(self._multiple_gpus) > 1:
            self._network = self._network.module
        self._build_reference(self.train_loader_for_protonet)

    def _train(self, train_loader, test_loader):
        self._network.to(self._device)

        optimizer = self.get_optimizer()
        scheduler = self.get_scheduler(optimizer)

        if self._cur_task > 0:
            self._init_prompt(optimizer)

        if self._cur_task > 0 and self.args["reinit_optimizer"]:
            optimizer = self.get_optimizer()

        self._init_train(train_loader, test_loader, optimizer, scheduler)

    def get_optimizer(self):
        if self.args['optimizer'] == 'sgd':
            optimizer = optim.SGD(
                filter(lambda p: p.requires_grad, self._network.parameters()),
                momentum=0.9,
                lr=self.init_lr,
                weight_decay=self.weight_decay
            )
        elif self.args['optimizer'] == 'adam':
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, self._network.parameters()),
                lr=self.init_lr,
                weight_decay=self.weight_decay
            )
        elif self.args['optimizer'] == 'adamw':
            optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad, self._network.parameters()),
                lr=self.init_lr,
                weight_decay=self.weight_decay
            )
        return optimizer

    def get_scheduler(self, optimizer):
        if self.args["scheduler"] == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=self.args['tuned_epoch'], eta_min=self.min_lr)
        elif self.args["scheduler"] == 'steplr':
            scheduler = optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=self.args["init_milestones"], gamma=self.args["init_lr_decay"])
        elif self.args["scheduler"] == 'constant':
            scheduler = None
        return scheduler

    def _init_prompt(self, optimizer):
        args = self.args
        model = self._network.backbone
        task_id = self._cur_task

        if args["prompt_pool"] and args["shared_prompt_pool"]:
            prev_start = (task_id - 1) * args["top_k"]
            prev_end = task_id * args["top_k"]
            cur_start = prev_end
            cur_end = (task_id + 1) * args["top_k"]
            if (prev_end > args["size"]) or (cur_end > args["size"]):
                pass
            else:
                cur_idx = (slice(None), slice(None), slice(cur_start, cur_end)) if args["use_prefix_tune_for_e_prompt"] else (slice(None), slice(cur_start, cur_end))
                prev_idx = (slice(None), slice(None), slice(prev_start, prev_end)) if args["use_prefix_tune_for_e_prompt"] else (slice(None), slice(prev_start, prev_end))
                with torch.no_grad():
                    model.e_prompt.prompt.grad.zero_()
                    model.e_prompt.prompt[cur_idx] = model.e_prompt.prompt[prev_idx]
                    optimizer.param_groups[0]['params'] = model.parameters()

        if args["prompt_pool"] and args["shared_prompt_key"]:
            prev_start = (task_id - 1) * args["top_k"]
            prev_end = task_id * args["top_k"]
            cur_start = prev_end
            cur_end = (task_id + 1) * args["top_k"]
            if (prev_end > args["size"]) or (cur_end > args["size"]):
                pass
            else:
                cur_idx = (slice(cur_start, cur_end))
                prev_idx = (slice(prev_start, prev_end))
            with torch.no_grad():
                model.e_prompt.prompt_key.grad.zero_()
                model.e_prompt.prompt_key[cur_idx] = model.e_prompt.prompt_key[prev_idx]
                optimizer.param_groups[0]['params'] = model.parameters()

    def _init_train(self, train_loader, test_loader, optimizer, scheduler):
        prog_bar = tqdm(range(self.args['tuned_epoch']))
        for _, epoch in enumerate(prog_bar):
            self._network.backbone.train()
            self._network.original_backbone.eval()

            losses = 0.0
            correct, total = 0, 0
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)

                output = self._network(inputs, task_id=self._cur_task, train=True)
                logits = output["logits"][:, :self._total_classes]
                logits[:, :self._known_classes] = float('-inf')

                loss = F.cross_entropy(logits, targets.long())
                if self.args["pull_constraint"] and 'reduce_sim' in output:
                    loss = loss - self.args["pull_constraint_coeff"] * output['reduce_sim']

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()

                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            if scheduler:
                scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)

            if (epoch + 1) % 5 == 0:
                test_acc = self._compute_accuracy(self._network, test_loader)
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}, Test_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    self.args['tuned_epoch'],
                    losses / len(train_loader),
                    train_acc,
                    test_acc,
                )
            else:
                info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                    self._cur_task,
                    epoch + 1,
                    self.args['tuned_epoch'],
                    losses / len(train_loader),
                    train_acc,
                )
            prog_bar.set_description(info)

        logging.info(info)

    def _compute_accuracy(self, model, loader):
        model.eval()
        correct, total = 0, 0
        for i, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outputs = model(inputs, task_id=self._cur_task)["logits"][:, :self._total_classes]
            predicts = torch.max(outputs, dim=1)[1]
            correct += (predicts.cpu() == targets).sum()
            total += len(targets)
        return np.around(tensor2numpy(correct) * 100 / total, decimals=2)

    @torch.no_grad()
    def _build_reference(self, train_loader):
        model = self._network
        model.eval()

        if self.use_rp_ridge:
            M = self.proj_dim
            if self.proj_matrix is None:
                g = torch.Generator().manual_seed(0)
                self.proj_matrix = (torch.randn(768, M, generator=g) / (768 ** 0.5)).to(self._device)
                self.feature_gram = torch.zeros(M, M, device=self._device)
            if self.feature_label_corr is None:
                self.feature_label_corr = torch.zeros(M, self._total_classes, device=self._device)
            elif self.feature_label_corr.size(1) < self._total_classes:
                pad = torch.zeros(M, self._total_classes - self.feature_label_corr.size(1), device=self._device)
                self.feature_label_corr = torch.cat([self.feature_label_corr, pad], dim=1)

        emb_list, label_list = [], []
        with torch.no_grad():
            for _, data, label in train_loader:
                data = data.to(self._device)
                label = label.to(self._device)
                emb = model.backbone.forward_reference(data)
                emb_list.append(emb.cpu())
                label_list.append(label.cpu())
                if self.use_rp_ridge:
                    h = torch.relu(emb @ self.proj_matrix)
                    self.feature_gram += h.t() @ h
                    onehot = torch.zeros(label.size(0), self.feature_label_corr.size(1), device=self._device)
                    onehot[torch.arange(label.size(0)), label] = 1.0
                    self.feature_label_corr += h.t() @ onehot
                    self.num_seen_samples += label.size(0)

        emb_all = torch.cat(emb_list, dim=0)
        label_all = torch.cat(label_list, dim=0)

        class_list = np.unique(self.train_dataset_for_protonet.labels)
        for class_index in class_list:
            idx = (label_all == class_index).nonzero().squeeze(-1)
            proto = emb_all[idx].mean(0)
            model.fc_ref.weight.data[class_index] = proto.to(self._device)

        if self.use_rp_ridge:
            lam = self.rp_ridge_lambda * self.num_seen_samples
            A = self.feature_gram.clone()
            A.diagonal().add_(lam)
            model.proj_matrix = self.proj_matrix
            model.W_out = torch.linalg.solve(A, self.feature_label_corr)
            logging.info(
                "RP router: n={} lambda={:.3g} classes={}".format(
                    self.num_seen_samples, lam, self.feature_label_corr.size(1)
                )
            )

        model.use_arbitration = self.use_arbitration
        if self.log_arb_stats:
            model.reset_arb_stats()
        if self.use_gmm_delta:
            self._update_arb_threshold()

    def _update_arb_threshold(self):
        if self._cur_task == 0:
            return
        model = self._network
        model.eval()
        cur = self._cur_task
        ds = self.data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes),
            source="train", mode="test",
        )
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=False, num_workers=num_workers)
        all_cls = torch.arange(self._total_classes, device=self._device)
        true_cols = model._class_to_task(all_cls) == cur
        rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        W = []
        for _, x, _y in loader:
            x = x.to(self._device)
            if model.original_backbone is not None:
                cls_features = model.original_backbone(x)['pre_logits']
            else:
                cls_features = None
            out = model.backbone(x, task_id=model._cur_task, cls_features=cls_features, train=False)
            logits = out['logits'][:, :self._total_classes]
            t_pri = model._class_to_task(logits.argmax(dim=1))
            m_global = logits.max(dim=1).values
            m_true = logits[:, true_cols].max(dim=1).values
            wrong = t_pri != cur
            if wrong.any():
                W.append((m_global[wrong] - m_true[wrong]).detach().cpu())
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        torch.set_rng_state(rng)
        if W:
            Wc = torch.cat(W)
            self.misroute_margins = Wc if self.misroute_margins is None else torch.cat([self.misroute_margins, Wc])
        if self.misroute_margins is not None and self.misroute_margins.numel() > 0:
            arb_threshold = _fit_gmm_threshold(self.misroute_margins.numpy())
            if np.isfinite(arb_threshold) and arb_threshold >= 0:
                model.arb_threshold = float(arb_threshold)
                logging.info("[GMM-threshold] arb_threshold={:.4f} (|W|={})".format(
                    model.arb_threshold, int(self.misroute_margins.numel())))

    def eval_task(self):
        y_pred_pri, y_pred_final, y_true = self._eval_cnn(self.test_loader)
        cnn_accy_pri = self._evaluate(y_pred_pri, y_true)
        cnn_accy_final = self._evaluate(y_pred_final, y_true)
        return cnn_accy_pri, cnn_accy_final

    def _eval_cnn(self, loader):
        self._network.eval()
        y_pred_pri, y_pred_final, y_true = [], [], []
        for _, (_, inputs, targets) in enumerate(loader):
            inputs_dev = inputs.to(self._device)
            targets_dev = targets.to(self._device)
            with torch.no_grad():
                staged = self._network.compute_stages(inputs_dev, targets=targets_dev, total_classes=self._total_classes)
            primary_scores = staged["primary_scores"]
            logits_final = staged["logits_final"]
            pred_pri = torch.topk(primary_scores, k=self.topk, dim=1, largest=True, sorted=True)[1]
            pred_final = torch.topk(logits_final, k=self.topk, dim=1, largest=True, sorted=True)[1]
            y_pred_pri.append(pred_pri.cpu().numpy())
            y_pred_final.append(pred_final.cpu().numpy())
            y_true.append(targets.numpy())

        return (np.concatenate(y_pred_pri), np.concatenate(y_pred_final), np.concatenate(y_true))
