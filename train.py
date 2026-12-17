#!/usr/bin/env python
"""Training script for Head-Routed Complementary Learning (HRCL).

This file contains only the code paths used in the paper:

  * UR   -- unimodal cross-entropy regularization with a shared classifier
            (``--gamma``, warmed up after ``--start`` epochs);
  * CCS  -- complementary error routing (``--ced``) with the stop-gradient
            fused-context wrong-branch loss (``--ced_ctx_wrong``);
  * HRSR -- loser-abstention + batch-equilibrium scale hinge (``--ced_lsh``)
            whose gradient is routed only to the shared readout head
            (``--ced_head_only``).  Without ``--ced_head_only`` the same hinge
            updates the full network (the Full-SR ablation).

Example (CREMA-D, full HRCL):
    python train.py --ckpt_path outputs/CREMAD_hrcl --dataset CREMAD \
        --modulation Normal --train --gamma 4 --T 8.0 --epochs 100 \
        --batch_size 64 --gpu_ids 0 --random_seed 0 \
        --ced --ced_start 5 --ced_lsh 0.05 --ced_ctx_wrong --ced_head_only
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.CramedDataset import CramedDataset
from dataset.KSDataset import KSDataset
from dataset.AVEDataset import AVEDataset
from models.basic_model import make_av_model
from utils.utils import setup_seed, weight_init


def get_arguments():
    parser = argparse.ArgumentParser(description='HRCL training')
    parser.add_argument('--dataset', default='CREMAD', type=str,
                        choices=['CREMAD', 'KineticSound', 'AVE'])
    parser.add_argument('--modulation', default='Normal', type=str, choices=['Normal'],
                        help='HRCL uses no encoder gradient modulation (Normal lane)')
    parser.add_argument('--fusion_method', default='concat', type=str, choices=['concat'])
    parser.add_argument('--fps', default=1, type=int)
    parser.add_argument('--use_video_frames', default=3, type=int)
    parser.add_argument('--num_frame', default=1, type=int, help='use how many frames for train')
    parser.add_argument('--audio_path', default='./train_test_data/CREMA-D/AudioWAV', type=str)
    parser.add_argument('--visual_path', default='./train_test_data/CREMA-D', type=str)
    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--optimizer', default='sgd', type=str, choices=['sgd'])
    parser.add_argument('--learning_rate', default=0.001, type=float, help='initial learning rate')
    parser.add_argument('--lr_decay_step', default='[70,150]', type=str, help='where learning rate decays')
    parser.add_argument('--lr_decay_ratio', default=0.1, type=float, help='decay coefficient')
    parser.add_argument('--modulation_starts', default=0, type=int, help='tag kept for checkpoint naming')
    parser.add_argument('--modulation_ends', default=50, type=int, help='tag kept for checkpoint naming')
    parser.add_argument('--ckpt_path', required=True, type=str, help='path to save trained models')
    parser.add_argument('--train', action='store_true', help='turn on train mode')
    parser.add_argument('--random_seed', default=0, type=int)
    parser.add_argument('--gpu_ids', default='0', type=str, help='GPU ids')
    parser.add_argument('--modality', type=str, default='full', choices=['full'])
    parser.add_argument('--backbone', type=str, default='resnet', choices=['resnet'])
    parser.add_argument('--gamma', type=float, default=1.0, help='unimodal regularization weight (UR)')
    parser.add_argument('--T', type=float, default=8.0, help='tag kept for checkpoint naming')
    parser.add_argument('--start', type=int, default=5, help='UR warm-up: gamma applies for epoch > start')
    parser.add_argument('--gamma_gate', type=int, default=1, choices=[0, 1],
                        help='1: apply gamma only after --start (ARL reference warm-up)')
    parser.add_argument('--label_smoothing', default=0.0, type=float)
    parser.add_argument('--keep_best_only', action='store_true',
                        help='delete the superseded checkpoint on each new best')
    # ---- CCS / HRSR -----------------------------------------------------------
    parser.add_argument('--ced', action='store_true',
                        help='CCS: replace fused CE by the wrong-branch CE on exactly-one-correct samples')
    parser.add_argument('--ced_start', type=int, default=5)
    parser.add_argument('--ced_end', type=int, default=10000)
    parser.add_argument('--ced_weight', type=float, default=1.0)
    parser.add_argument('--ced_ctx_wrong', action='store_true',
                        help='on vetoed complementary samples, compute the wrong-branch CE in the context of '
                             'stop-gradient right-branch logits: CE(z_wrong + sg(z_fused - z_wrong), y)')
    parser.add_argument('--ced_lsh', default=0.0, type=float,
                        help='HRSR coefficient: loser-abstention hinge on vetoed complementary samples plus '
                             'batch-equilibrium hinge on both-right samples')
    parser.add_argument('--ced_lsh_rho', default=1.0, type=float,
                        help='ratio rho in (0, 1] for the wrong-branch norm cap relative to the right branch')
    parser.add_argument('--ced_head_only', action='store_true',
                        help='route the scale-hinge gradient ONLY to the readout head fc_out '
                             '(zero scale-penalty gradient to the encoders)')
    return parser.parse_args()


def _get_module(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def expand_audio_channels(spec, args):
    """spec: (B, 257, T) raw log-magnitude spectrogram -> (B, 1, 257, T)."""
    return spec.unsqueeze(1).float()


def forward_model(model, spec, image, args):
    return model(expand_audio_channels(spec, args), image.float())


def train_epoch(args, epoch, model, device, dataloader, optimizer, scheduler):
    _ls = float(getattr(args, 'label_smoothing', 0.0) or 0.0)
    criterion = nn.CrossEntropyLoss(label_smoothing=_ls) if _ls > 0 else nn.CrossEntropyLoss()

    def _ce(logits, target):
        return criterion(logits, target)

    if scheduler is not None:
        scheduler.step()

    if epoch < 20:
        print(epoch, optimizer.param_groups[0]['lr'])

    model.train()
    args.training_now = True
    _get_module(model).args.current_epoch = epoch
    print("Start training ... ")

    _loss = 0
    _loss_a = 0
    _loss_v = 0

    for step, (spec, image, label) in enumerate(tqdm(dataloader, desc="Epoch {}/{}".format(epoch, args.epochs))):
        spec = spec.to(device)
        image = image.to(device)
        label = label.to(device)

        optimizer.zero_grad()
        out, out_a, out_v = forward_model(model, spec, image, args)

        loss_a = _ce(out_a, label)
        loss_v = _ce(out_v, label)
        loss_f = _ce(out, label)
        _ced_lsh_loss = None
        _ced_rp_delta = None

        # ---- CCS (+ optional HRSR) -------------------------------------------
        if getattr(args, 'ced', False) and int(args.ced_start) <= epoch < int(args.ced_end):
            _ca = out_a.detach().argmax(1).eq(label)
            _cv = out_v.detach().argmax(1).eq(label)
            _only_a = _ca & ~_cv       # audio right: replace fused CE with visual CE
            _only_v = _cv & ~_ca       # visual right: replace fused CE with audio CE
            _ce_raw = torch.nn.functional.cross_entropy(
                out, label, reduction='none', label_smoothing=_ls)
            _ce_a0 = torch.nn.functional.cross_entropy(
                out_a, label, reduction='none', label_smoothing=_ls)
            _ce_v0 = torch.nn.functional.cross_entropy(
                out_v, label, reduction='none', label_smoothing=_ls)

            _gate_a, _gate_v = _only_a, _only_v
            _ced_w = float(args.ced_weight)
            _ce_a_eff = _ce_a0
            _ce_v_eff = _ce_v0
            if getattr(args, 'ced_ctx_wrong', False):
                # Stop-gradient fused context: forward equals the fused logits,
                # backward reaches only the failing modality.
                _fused_wrong = out.detach().argmax(1).ne(label)
                _out_ctx_v = out_v + (out - out_v).detach()
                _out_ctx_a = out_a + (out - out_a).detach()
                _ce_ctx_v0 = torch.nn.functional.cross_entropy(
                    _out_ctx_v, label, reduction='none', label_smoothing=_ls)
                _ce_ctx_a0 = torch.nn.functional.cross_entropy(
                    _out_ctx_a, label, reduction='none', label_smoothing=_ls)
                _ce_v_eff = torch.where(_fused_wrong, _ce_ctx_v0, _ce_v0)
                _ce_a_eff = torch.where(_fused_wrong, _ce_ctx_a0, _ce_a0)
            loss_f = torch.where(_gate_a, _ced_w * _ce_v_eff,
                                 torch.where(_gate_v, _ced_w * _ce_a_eff, _ce_raw)).mean()

            _lsh_coef = float(getattr(args, 'ced_lsh', 0.0))
            if _lsh_coef > 0.0:
                _rho = float(getattr(args, 'ced_lsh_rho', 1.0))
                # Centered logit norms (the class-common bias cancels).
                _na_c = (out_a - out_a.mean(dim=1, keepdim=True)).norm(dim=1)
                _nv_c = (out_v - out_v.mean(dim=1, keepdim=True)).norm(dim=1)
                # Loser-abstention hinge on vetoed complementary samples.
                _fused_w_lsh = out.detach().argmax(1).ne(label)
                _lose_v = (_only_a & _fused_w_lsh).float() * F.relu(_nv_c - _rho * _na_c.detach()).pow(2)
                _lose_a = (_only_v & _fused_w_lsh).float() * F.relu(_na_c - _rho * _nv_c.detach()).pow(2)
                _lsh_part1 = (_lose_v + _lose_a).mean()
                # Batch-equilibrium hinge on both-right samples.
                _both_right = _ca & _cv
                if _both_right.any():
                    _mean_na_br = _na_c[_both_right].mean()
                    _mean_nv_br = _nv_c[_both_right].mean()
                    _lsh_part2 = (F.relu(_mean_na_br - _mean_nv_br.detach()).pow(2) +
                                  F.relu(_mean_nv_br - _mean_na_br.detach()).pow(2))
                else:
                    _lsh_part2 = out.new_tensor(0.0)
                _ced_lsh_loss = _lsh_coef * (_lsh_part1 + _lsh_part2)
            if step % 50 == 0:
                print('    [ced] only_audio={:.3f} only_visual={:.3f}'.format(
                    float(_only_a.float().mean()), float(_only_v.float().mean())), flush=True)
                if _ced_lsh_loss is not None:
                    print('    [lsh] part1={:.4f} part2={:.4f} total={:.4f}'.format(
                        float(_lsh_part1.detach()), float(_lsh_part2.detach()),
                        float(_ced_lsh_loss.detach())), flush=True)

        # UR warm-up: gamma applies only for epoch > start (ARL reference).
        eff_gamma = 1 if (args.gamma_gate and epoch <= args.start) else args.gamma
        loss_cls = (loss_a + loss_v) * eff_gamma + loss_f

        # ---- HRSR gradient routing -------------------------------------------
        if getattr(args, 'ced_head_only', False):
            if _ced_lsh_loss is not None:
                # The hinge value is logged but detached from the encoder graph;
                # its gradient is added to fc_out only, after loss.backward().
                _ced_rp_delta = _ced_lsh_loss if _ced_rp_delta is None else (_ced_rp_delta + _ced_lsh_loss)
                loss_cls = loss_cls + _ced_lsh_loss.detach()
        else:
            if _ced_lsh_loss is not None:
                loss_cls = loss_cls + _ced_lsh_loss

        loss = loss_cls
        _rp_fc_params = None
        _rp_fc_grads = None
        if _ced_rp_delta is not None:
            _rp_fc_params = list(_get_module(model).fusion_module.fc_out.parameters())
            _rp_fc_grads = torch.autograd.grad(_ced_rp_delta, _rp_fc_params, retain_graph=True)
        loss.backward()
        if _rp_fc_grads is not None:
            for _p_fc, _g_rp in zip(_rp_fc_params, _rp_fc_grads):
                if _p_fc.grad is not None and _g_rp is not None:
                    _p_fc.grad.add_(_g_rp)

        nn.utils.clip_grad_norm_(model.parameters(), max_norm=40, norm_type=2)
        optimizer.step()

        _loss += loss.item()
        _loss_a += loss_a.item()
        _loss_v += loss_v.item()

    return _loss / len(dataloader), _loss_a / len(dataloader), _loss_v / len(dataloader)


def valid(args, model, device, dataloader):
    softmax = nn.Softmax(dim=1)
    args.training_now = False

    if args.dataset == 'KineticSound':
        n_classes = 34
    elif args.dataset == 'CREMAD':
        n_classes = 6
    elif args.dataset == 'AVE':
        n_classes = 28
    else:
        raise NotImplementedError('Incorrect dataset name {}'.format(args.dataset))

    with torch.no_grad():
        model.eval()
        num = [0.0 for _ in range(n_classes)]
        acc = [0.0 for _ in range(n_classes)]
        acc_a = [0.0 for _ in range(n_classes)]
        acc_v = [0.0 for _ in range(n_classes)]

        for step, (spec, image, label) in enumerate(dataloader):
            spec = spec.to(device)
            image = image.to(device)
            label = label.to(device)

            out, out_a, out_v = forward_model(model, spec, image, args)
            prediction = softmax(out)
            pred_v = softmax(out_v)
            pred_a = softmax(out_a)

            for i in range(image.shape[0]):
                ma = np.argmax(prediction[i].cpu().data.numpy())
                v = np.argmax(pred_v[i].cpu().data.numpy())
                a = np.argmax(pred_a[i].cpu().data.numpy())
                num[label[i]] += 1.0
                if np.asarray(label[i].cpu()) == ma:
                    acc[label[i]] += 1.0
                if np.asarray(label[i].cpu()) == v:
                    acc_v[label[i]] += 1.0
                if np.asarray(label[i].cpu()) == a:
                    acc_a[label[i]] += 1.0

    return sum(acc) / sum(num), sum(acc_a) / sum(num), sum(acc_v) / sum(num)


def main():
    args = get_arguments()
    if float(args.ced_lsh) < 0:
        raise ValueError('--ced_lsh must be >= 0')
    if not (0.0 < float(args.ced_lsh_rho) <= 1.0):
        raise ValueError('--ced_lsh_rho must be in (0, 1]')
    if (float(args.ced_lsh) > 0 or args.ced_ctx_wrong) and not args.ced:
        raise ValueError('--ced_lsh and --ced_ctx_wrong require --ced')
    if args.ced_head_only and float(args.ced_lsh) <= 0:
        raise ValueError('--ced_head_only routes the --ced_lsh gradient; set --ced_lsh > 0')
    print(args)

    setup_seed(args.random_seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_ids
    gpu_ids = list(range(torch.cuda.device_count()))

    use_cuda = (torch.cuda.is_available() and gpu_ids)
    if use_cuda:
        device = torch.device('cuda:0')
        print('Using CUDA device(s): {}'.format(gpu_ids))
    else:
        device = torch.device('cpu')
        print('CUDA not available -> running on CPU.')

    model = make_av_model(args)
    model.apply(weight_init)
    model.to(device)
    if use_cuda:
        model = torch.nn.DataParallel(model, device_ids=gpu_ids)
        model.cuda()

    optimizer = optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, eval(args.lr_decay_step), args.lr_decay_ratio)

    if args.dataset == 'KineticSound':
        train_dataset = KSDataset(args, mode='train')
        test_dataset = KSDataset(args, mode='test')
    elif args.dataset == 'CREMAD':
        train_dataset = CramedDataset(args, mode='train')
        test_dataset = CramedDataset(args, mode='test')
    elif args.dataset == 'AVE':
        train_dataset = AVEDataset(args, mode='train')
        test_dataset = AVEDataset(args, mode='test')
    else:
        raise NotImplementedError('Incorrect dataset name {}!'.format(args.dataset))

    _num_workers = 32 if use_cuda else 0
    _pin_memory = use_cuda
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size,
                                  shuffle=True, num_workers=_num_workers, pin_memory=_pin_memory, drop_last=True)
    # Full-test evaluation: no drop_last (AVE's class-grouped test file would
    # otherwise discard an entire tail class).
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size,
                                 shuffle=False, num_workers=_num_workers, pin_memory=_pin_memory, drop_last=False)

    if not os.path.exists(args.ckpt_path):
        os.makedirs(args.ckpt_path)
    log_path = os.path.join(args.ckpt_path, args.dataset + '_' + args.modality + '.csv')
    if args.train:
        with open(log_path, 'a+', newline='') as csvfile:
            writer = csv.writer(csvfile, delimiter=",")
            writer.writerow([1000, 1000, 1000])

        _prev_best_ckpt = None
        best_acc = 0.0

        for epoch in range(args.epochs):
            print('Epoch: {}: '.format(epoch))
            args.epoch_now = epoch
            batch_loss, batch_loss_a, batch_loss_v = train_epoch(
                args, epoch, model, device, train_dataloader, optimizer, scheduler)
            acc, acc_a, acc_v = valid(args, model, device, test_dataloader)
            print("acc", acc, acc_a, acc_v)
            with open(log_path, 'a+', newline='') as csvfile:
                writer = csv.writer(csvfile, delimiter=",")
                writer.writerow([acc, acc_a, acc_v])

            if acc > best_acc and epoch > 0:
                best_acc = float(acc)
                model_name = 'best_model_of_dataset_{}_{}_gamma_{}_T_{}_' \
                             'optimizer_{}_modulate_starts_{}_ends_{}_' \
                             'epoch_{}_acc_{}.pth'.format(args.dataset,
                                                          args.modulation,
                                                          args.gamma,
                                                          args.T,
                                                          args.optimizer,
                                                          args.modulation_starts,
                                                          args.modulation_ends,
                                                          epoch, acc)
                saved_dict = {'saved_epoch': epoch,
                              'modulation': args.modulation,
                              'fusion': args.fusion_method,
                              'backbone': args.backbone,
                              'encoder': 'resnet18',
                              'acc': acc,
                              'model': model.state_dict(),
                              'optimizer': optimizer.state_dict(),
                              'scheduler': scheduler.state_dict()}
                save_dir = os.path.join(args.ckpt_path, model_name)
                torch.save(saved_dict, save_dir)
                if args.keep_best_only and _prev_best_ckpt and _prev_best_ckpt != save_dir \
                        and os.path.exists(_prev_best_ckpt):
                    os.remove(_prev_best_ckpt)
                    print('Removed superseded checkpoint {}.'.format(_prev_best_ckpt))
                _prev_best_ckpt = save_dir
                print('The best model has been saved at {}.'.format(save_dir))
                print("Loss: {:.3f}, Acc: {:.3f}, Best Acc: {:.3f}".format(batch_loss, acc, best_acc))


if __name__ == '__main__':
    main()
