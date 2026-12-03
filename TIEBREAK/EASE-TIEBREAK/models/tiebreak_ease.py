import logging
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from torch import optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from utils.inc_net import TiebreakEaseNet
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
        self._network = TiebreakEaseNet(args, True)

        self.args = args
        self.batch_size = args["batch_size"]
        self.init_lr = args["init_lr"]
        self.weight_decay = args["weight_decay"] if args["weight_decay"] is not None else 0.0005
        self.min_lr = args["min_lr"] if args["min_lr"] is not None else 1e-8
        self.init_cls = args["init_cls"]
        self.inc = args["increment"]

        self.use_exemplars = args["use_old_data"]
        self.use_init_ptm = args["use_init_ptm"]
        self.use_diagonal = args["use_diagonal"]

        self.recalc_sim = args["recalc_sim"]
        self.alpha = args["alpha"]
        self.beta = args["beta"]

        self.moni_adam = args["moni_adam"]
        self.adapter_num = args["adapter_num"]

        if self.moni_adam:
            self.use_init_ptm = True
            self.alpha = 1
            self.beta = 1

        self.use_arbitration = args.get("use_arbitration", True)
        self.log_arb_stats = args.get("log_arb_stats", True)

        self.use_rp_ridge = args.get("use_rp_ridge", True)
        self.proj_dim = args.get("proj_dim", 10000)
        self.rp_ridge_lambda = args.get("rp_ridge_lambda", 2.0)
        self.proj_matrix = None
        self.feature_gram = None
        self.feature_label_corr = None
        self.num_seen_samples = 0

        self._class_to_task_list = []

        self.use_gmm_delta = args.get("use_gmm_delta", True)
        self.misroute_margins = None

    def after_task(self):
        self._known_classes = self._total_classes
        self._network.freeze()
        self._network.backbone.add_adapter_to_list()

    def get_cls_range(self, task_id):
        if task_id == 0:
            start_cls = 0
            end_cls = self.init_cls
        else:
            start_cls = self.init_cls + (task_id - 1) * self.inc
            end_cls = start_cls + self.inc
        return start_cls, end_cls

    def replace_fc(self, train_loader):
        model = self._network
        model = model.eval()

        with torch.no_grad():
            if self.use_init_ptm:
                start_idx = -1
            else:
                start_idx = 0

            for index in range(start_idx, self._cur_task + 1):
                if self.moni_adam:
                    if index > self.adapter_num - 1:
                        break
                elif self.use_diagonal and index != -1 and index != self._cur_task:
                    continue

                embedding_list, label_list = [], []
                for i, batch in enumerate(train_loader):
                    (_, data, label) = batch
                    data = data.to(self._device)
                    label = label.to(self._device)
                    embedding = model.backbone.forward_proto(data, adapt_index=index)
                    embedding_list.append(embedding.cpu())
                    label_list.append(label.cpu())

                embedding_list = torch.cat(embedding_list, dim=0)
                label_list = torch.cat(label_list, dim=0)

                class_list = np.unique(self.train_dataset_for_protonet.labels)
                for class_index in class_list:
                    data_index = (label_list == class_index).nonzero().squeeze(-1)
                    embedding = embedding_list[data_index]
                    proto = embedding.mean(0)
                    if self.use_init_ptm:
                        model.fc.weight.data[class_index, (index + 1) * self._network.out_dim:(index + 2) * self._network.out_dim] = proto
                    else:
                        model.fc.weight.data[class_index, index * self._network.out_dim:(index + 1) * self._network.out_dim] = proto

            if self.use_exemplars and self._cur_task > 0:
                embedding_list = []
                label_list = []
                dataset = self.data_manager.get_dataset(np.arange(0, self._known_classes), source="train", mode="test")
                loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=num_workers)
                for i, batch in enumerate(loader):
                    (_, data, label) = batch
                    data = data.to(self._device)
                    label = label.to(self._device)
                    embedding = model.backbone.forward_proto(data, adapt_index=self._cur_task)
                    embedding_list.append(embedding.cpu())
                    label_list.append(label.cpu())
                embedding_list = torch.cat(embedding_list, dim=0)
                label_list = torch.cat(label_list, dim=0)

                class_list = np.unique(dataset.labels)
                for class_index in class_list:
                    data_index = (label_list == class_index).nonzero().squeeze(-1)
                    embedding = embedding_list[data_index]
                    proto = embedding.mean(0)
                    model.fc.weight.data[class_index, -self._network.out_dim:] = proto

        if not (self.use_diagonal or self.use_exemplars):
            if self.recalc_sim:
                self.solve_sim_reset()
            else:
                self.solve_similarity()

        if self.use_rp_ridge:
            M = self.proj_dim
            if self.proj_matrix is None:
                g = torch.Generator().manual_seed(0)
                self.proj_matrix = (torch.randn(model.out_dim, M, generator=g)
                              / (model.out_dim ** 0.5)).to(self._device)
                self.feature_gram = torch.zeros(M, M, device=self._device)
            if self.feature_label_corr is None:
                self.feature_label_corr = torch.zeros(M, self._total_classes, device=self._device)
            elif self.feature_label_corr.size(1) < self._total_classes:
                pad = torch.zeros(M, self._total_classes - self.feature_label_corr.size(1), device=self._device)
                self.feature_label_corr = torch.cat([self.feature_label_corr, pad], dim=1)

        emb_ref_list, label_list2 = [], []
        with torch.no_grad():
            for _, data, label in train_loader:
                data = data.to(self._device)
                label = label.to(self._device)
                ref_feat = model.backbone.forward_reference(data)
                emb_ref_list.append(ref_feat.cpu())
                label_list2.append(label.cpu())

                if self.use_rp_ridge:
                    h = torch.relu(ref_feat @ self.proj_matrix)
                    self.feature_gram += h.t() @ h
                    onehot = torch.zeros(label.size(0), self.feature_label_corr.size(1), device=self._device)
                    onehot[torch.arange(label.size(0)), label] = 1.0
                    self.feature_label_corr += h.t() @ onehot
                    self.num_seen_samples += label.size(0)

        emb_ref_all = torch.cat(emb_ref_list, dim=0)
        label_all = torch.cat(label_list2, dim=0)

        class_list = np.unique(self.train_dataset_for_protonet.labels)
        for class_index in class_list:
            idx = (label_all == class_index).nonzero().squeeze(-1)
            proto_ref = emb_ref_all[idx].mean(0)
            model.fc_ref.weight.data[class_index] = proto_ref.to(self._device)

        if self.use_rp_ridge:
            lam = self.rp_ridge_lambda * self.num_seen_samples
            A = self.feature_gram.clone()
            A.diagonal().add_(lam)
            model.proj_matrix = self.proj_matrix
            model.W_out = torch.linalg.solve(A, self.feature_label_corr)
            logging.info("RP router: n={} lambda={:.3g} classes={}".format(
                self.num_seen_samples, lam, self.feature_label_corr.size(1)))

        self._class_to_task_list.extend([self._cur_task] * len(class_list))
        model.class_to_task = torch.tensor(self._class_to_task_list, dtype=torch.long)
        model.use_arbitration = self.use_arbitration
        if self.log_arb_stats:
            model.reset_arb_stats()

        if self.use_gmm_delta:
            self._update_arb_threshold()

    @torch.no_grad()
    def _update_arb_threshold(self):
        if self._cur_task == 0:
            return
        model = self._network
        model.eval()
        cur = self._cur_task
        ds = self.data_manager.get_dataset(
            np.arange(self._known_classes, self._total_classes),
            source="train", mode="test")
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=False,
                            num_workers=num_workers)
        ct = model.class_to_task.to(self._device)
        true_cols = (ct == cur)
        rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        W = []
        for _, x, _y in loader:
            x = x.to(self._device)
            x_input = model.backbone.forward(x, True, use_init_ptm=model.use_init_ptm)
            logits = model._pri_logits(x_input)
            t_pri = ct[logits.argmax(dim=1)]
            m_global = logits.max(dim=1).values
            m_true = logits[:, true_cols].max(dim=1).values
            wrong = (t_pri != cur)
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

    def get_A_B_Ahat(self, task_id):
        if self.use_init_ptm:
            start_dim = (task_id + 1) * self._network.out_dim
            end_dim = start_dim + self._network.out_dim
        else:
            start_dim = task_id * self._network.out_dim
            end_dim = start_dim + self._network.out_dim

        start_cls, end_cls = self.get_cls_range(task_id)

        A = self._network.fc.weight.data[self._known_classes:, start_dim:end_dim]
        B = self._network.fc.weight.data[self._known_classes:, -self._network.out_dim:]
        A_hat = self._network.fc.weight.data[start_cls:end_cls, start_dim:end_dim]

        return A.cpu(), B.cpu(), A_hat.cpu()

    def solve_similarity(self):
        for task_id in range(self._cur_task):
            start_cls, end_cls = self.get_cls_range(task_id=task_id)
            A, B, A_hat = self.get_A_B_Ahat(task_id=task_id)

            similarity = torch.zeros(len(A_hat), len(A))
            for i in range(len(A_hat)):
                for j in range(len(A)):
                    similarity[i][j] = torch.cosine_similarity(A_hat[i], A[j], dim=0)
            similarity = F.softmax(similarity, dim=1)

            B_hat = torch.zeros(A_hat.shape[0], B.shape[1])
            for i in range(len(A_hat)):
                for j in range(len(A)):
                    B_hat[i] += similarity[i][j] * B[j]

            self._network.fc.weight.data[start_cls:end_cls, -self._network.out_dim:] = B_hat.to(self._device)

    def solve_sim_reset(self):
        for task_id in range(self._cur_task):
            if self.moni_adam and task_id > self.adapter_num - 2:
                break

            if self.use_init_ptm:
                range_dim = range(task_id + 2, self._cur_task + 2)
            else:
                range_dim = range(task_id + 1, self._cur_task + 1)
            for dim_id in range_dim:
                if self.moni_adam and dim_id > self.adapter_num:
                    break
                start_cls, end_cls = self.get_cls_range(task_id=task_id)

                start_dim = dim_id * self._network.out_dim
                end_dim = (dim_id + 1) * self._network.out_dim

                if self.use_init_ptm:
                    start_cls_old = self.init_cls + (dim_id - 2) * self.inc
                    end_cls_old = self._total_classes
                    start_dim_old = (task_id + 1) * self._network.out_dim
                    end_dim_old = (task_id + 2) * self._network.out_dim
                else:
                    start_cls_old = self.init_cls + (dim_id - 1) * self.inc
                    end_cls_old = self._total_classes
                    start_dim_old = task_id * self._network.out_dim
                    end_dim_old = (task_id + 1) * self._network.out_dim

                A = self._network.fc.weight.data[start_cls_old:end_cls_old, start_dim_old:end_dim_old].cpu()
                B = self._network.fc.weight.data[start_cls_old:end_cls_old, start_dim:end_dim].cpu()
                A_hat = self._network.fc.weight.data[start_cls:end_cls, start_dim_old:end_dim_old].cpu()

                similarity = torch.zeros(len(A_hat), len(A))
                for i in range(len(A_hat)):
                    for j in range(len(A)):
                        similarity[i][j] = torch.cosine_similarity(A_hat[i], A[j], dim=0)
                similarity = F.softmax(similarity, dim=1)

                B_hat = torch.zeros(A_hat.shape[0], B.shape[1])
                for i in range(len(A_hat)):
                    for j in range(len(A)):
                        B_hat[i] += similarity[i][j] * B[j]

                self._network.fc.weight.data[start_cls:end_cls, start_dim:end_dim] = B_hat.to(self._device)

    def incremental_train(self, data_manager):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        self._network.update_fc(self._total_classes)
        logging.info("Learning on {}-{}".format(self._known_classes, self._total_classes))

        self.data_manager = data_manager
        self.train_dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source="train", mode="train")
        self.train_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=num_workers)

        self.test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test")
        self.test_loader = DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=num_workers)

        self.train_dataset_for_protonet = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source="train", mode="test")
        self.train_loader_for_protonet = DataLoader(self.train_dataset_for_protonet, batch_size=self.batch_size, shuffle=True, num_workers=num_workers)

        if len(self._multiple_gpus) > 1:
            print('Multiple GPUs')
            self._network = nn.DataParallel(self._network, self._multiple_gpus)
        self._train(self.train_loader, self.test_loader)
        if len(self._multiple_gpus) > 1:
            self._network = self._network.module
        self.replace_fc(self.train_loader_for_protonet)

    def _train(self, train_loader, test_loader):
        self._network.to(self._device)

        if self._cur_task == 0 or self.init_cls == self.inc:
            optimizer = self.get_optimizer(lr=self.args["init_lr"])
            scheduler = self.get_scheduler(optimizer, self.args["init_epochs"])
        else:
            if "later_lr" not in self.args or self.args["later_lr"] == 0:
                self.args["later_lr"] = self.args["init_lr"]
            if "later_epochs" not in self.args or self.args["later_epochs"] == 0:
                self.args["later_epochs"] = self.args["init_epochs"]

            optimizer = self.get_optimizer(lr=self.args["later_lr"])
            scheduler = self.get_scheduler(optimizer, self.args["later_epochs"])

        self._init_train(train_loader, test_loader, optimizer, scheduler)

    def get_optimizer(self, lr):
        if self.args['optimizer'] == 'sgd':
            optimizer = optim.SGD(
                filter(lambda p: p.requires_grad, self._network.parameters()),
                momentum=0.9, lr=lr, weight_decay=self.weight_decay)
        elif self.args['optimizer'] == 'adam':
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, self._network.parameters()),
                lr=lr, weight_decay=self.weight_decay)
        elif self.args['optimizer'] == 'adamw':
            optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad, self._network.parameters()),
                lr=lr, weight_decay=self.weight_decay)
        return optimizer

    def get_scheduler(self, optimizer, epoch):
        if self.args["scheduler"] == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=epoch, eta_min=self.min_lr)
        elif self.args["scheduler"] == 'steplr':
            scheduler = optim.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=self.args["init_milestones"], gamma=self.args["init_lr_decay"])
        elif self.args["scheduler"] == 'constant':
            scheduler = None
        return scheduler

    def _init_train(self, train_loader, test_loader, optimizer, scheduler):
        if self.moni_adam:
            if self._cur_task > self.adapter_num - 1:
                return

        if self._cur_task == 0 or self.init_cls == self.inc:
            epochs = self.args['init_epochs']
        else:
            epochs = self.args['later_epochs']

        prog_bar = tqdm(range(epochs))

        for _, epoch in enumerate(prog_bar):
            self._network.train()
            losses = 0.0
            correct, total = 0, 0
            for i, (_, inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self._device), targets.to(self._device)

                aux_targets = targets.clone()
                aux_targets = torch.where(
                    aux_targets - self._known_classes >= 0,
                    aux_targets - self._known_classes, -1,
                )

                output = self._network(inputs, test=False)
                logits = output["logits"]
                loss = F.cross_entropy(logits, aux_targets)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()

                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(aux_targets.expand_as(preds)).cpu().sum()
                total += len(aux_targets)

            if scheduler:
                scheduler.step()
            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)

            info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                self._cur_task, epoch + 1, epochs, losses / len(train_loader), train_acc,
            )
            prog_bar.set_description(info)

        logging.info(info)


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
                staged = self._network.compute_stages(inputs_dev, targets=targets_dev)
            primary_scores = staged["primary_scores"]
            logits_final = staged["logits_final"]

            pred_pri = torch.topk(primary_scores, k=self.topk, dim=1, largest=True, sorted=True)[1]
            pred_final = torch.topk(logits_final, k=self.topk, dim=1, largest=True, sorted=True)[1]
            y_pred_pri.append(pred_pri.cpu().numpy())
            y_pred_final.append(pred_final.cpu().numpy())
            y_true.append(targets.numpy())

        return (np.concatenate(y_pred_pri), np.concatenate(y_pred_final), np.concatenate(y_true))
