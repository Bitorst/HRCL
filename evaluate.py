#!/usr/bin/env python
"""Full-test evaluation protocol used in the HRCL paper.

For every matching run directory, load the best checkpoint and report branch
accuracy, fused Accuracy and macro F1, the logit-norm ratio r, P(>=1 branch
correct), the labelled alpha oracle (reference only) and the last-10-epoch
training accuracy.  With ``--save`` the per-sample logits are cached so that
two runs can be compared with an exact two-sided binomial McNemar test:

    python evaluate.py --pattern 'CREMAD_hrcl' --dataset CREMAD --frames 3 --save
    python evaluate.py --compare outputs/cache/CREMAD_ur.npz outputs/cache/CREMAD_hrcl.npz
"""
import argparse
import csv
import glob
import os
import random

import numpy as np
import torch

from models.basic_model import make_av_model
from train import forward_model


def make_cfg(ds):
    p = dict(dataset=ds, modality='full', fusion_method='concat', backbone='resnet',
             fps=1, batch_size=64, num_frame=1, use_video_frames=3,
             current_epoch=0, start=5, audio_channels=1)
    if ds == 'CREMAD':
        p['audio_path'] = 'train_test_data/CREMA-D/AudioWAV'
        p['visual_path'] = 'train_test_data/CREMA-D'
    else:
        p['audio_path'] = ''
        p['visual_path'] = ''
    return argparse.Namespace(**p)


def build_ds(ds, cfg, split='test'):
    if ds == 'CREMAD':
        from dataset.CramedDataset import CramedDataset
        return CramedDataset(cfg, mode='test')
    if ds == 'AVE':
        from dataset.AVEDataset import AVEDataset
        return AVEDataset(cfg, mode='val' if split == 'val' else 'test')
    if ds == 'KineticSound':
        from dataset.KSDataset import KSDataset
        return KSDataset(cfg, mode='test')
    raise ValueError(ds)


def select_checkpoint(rd, checkpoint=None):
    if checkpoint is not None:
        return checkpoint
    checkpoints = [p for p in glob.glob(rd + '/*.pth') if '_acc_' in p]
    if not checkpoints:
        raise FileNotFoundError('no checkpoint containing _acc_ in ' + rd)
    return sorted(checkpoints, key=lambda p: float(p.rsplit('_acc_', 1)[1][:-4]))[-1]


def get_sample_ids(dataset, ds):
    if ds == 'CREMAD':
        values = getattr(dataset, 'audio', None)
        if values is None:
            raise ValueError('CREMAD dataset has no audio paths')
        ids = [os.path.splitext(os.path.basename(os.fspath(value)))[0] for value in values]
    else:
        ids = None
        fields = ('audio', 'audio_path_list', 'image', 'video_path_list')
        if ds == 'KineticSound':
            fields = ('video_path_list', 'audio', 'audio_path_list', 'image')
        for field in fields:
            values = getattr(dataset, field, None)
            if values is None:
                continue
            paths = list(values)
            if len(paths) != len(dataset):
                continue
            if all(isinstance(value, (str, os.PathLike)) for value in paths):
                ids = [os.fspath(value) for value in paths]
                break
        if ids is None:
            raise ValueError('{} dataset has no usable sample path list'.format(ds))
    if len(ids) != len(dataset):
        raise ValueError('sample id count {} != dataset size {}'.format(len(ids), len(dataset)))
    if len(set(ids)) != len(ids):
        raise ValueError('sample ids are not unique')
    return np.asarray(ids, dtype=str)


@torch.no_grad()
def collect(rd, ds, frames, batch_size, split='test', checkpoint=None, return_sample_ids=False):
    cfg = make_cfg(ds)
    cfg.batch_size = batch_size
    if ds == 'AVE':
        cfg.num_frame = frames
    elif ds == 'KineticSound':
        cfg.use_video_frames = frames
    ck = select_checkpoint(rd, checkpoint)
    saved = torch.load(ck, map_location='cpu')
    sd = saved['model']
    if any(k.endswith('log_scale_a') or k.endswith('log_scale_v') for k in sd):
        raise ValueError('decoupled-scale checkpoints are not supported by this repository')
    if any('audio_net.layer4.2' in k for k in sd):
        raise ValueError('only ResNet-18 checkpoints are supported by this repository')
    model = make_av_model(cfg)
    miss, unexp = model.load_state_dict({(k[7:] if k.startswith('module.') else k): v
                                         for k, v in sd.items()}, strict=False)
    assert not unexp, unexp
    assert all(('fuse_' in k) for k in miss), miss
    model = model.cuda().eval()
    np.random.seed(0)
    random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    dataset = build_ds(ds, cfg, split)
    sample_ids = get_sample_ids(dataset, ds) if return_sample_ids else None
    dl = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                     shuffle=False, num_workers=0, drop_last=False)
    A, V, O, Y = [], [], [], []
    for spec, image, y in dl:
        of, oa, ov = forward_model(model, spec.cuda(), image.cuda(), cfg)
        A.append(oa.cpu().numpy()); V.append(ov.cpu().numpy())
        O.append(of.cpu().numpy()); Y.append(y.numpy())
    result = (np.concatenate(A), np.concatenate(V), np.concatenate(O), np.concatenate(Y), ck)
    if return_sample_ids:
        if len(sample_ids) != len(result[3]):
            raise ValueError('sample id count does not match collected outputs')
        return result + (sample_ids,)
    return result


def acc(z, y):
    return float((z.argmax(1) == y).mean())


def macro_f1(z, y, n_classes):
    """Macro F1 averaged over ALL dataset classes (paper convention).

    Classes absent from the test split contribute F1 = 0, which matters for
    Kinetics-Sounds (34 classes, not all present in the test split).
    """
    pred = z.argmax(1)
    f1s = []
    for c in range(n_classes):
        tp = float(np.sum((pred == c) & (y == c)))
        fp = float(np.sum((pred == c) & (y != c)))
        fn = float(np.sum((pred != c) & (y == c)))
        p = tp / (tp + fp) if tp + fp > 0 else 0.0
        r = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1s.append(2 * p * r / (p + r) if p + r > 0 else 0.0)
    return float(np.mean(f1s))


def read_last10(rd):
    """Read the final ten epochs of the LATEST run only (CSV is append-only across reruns)."""
    files = glob.glob(rd + '/*_full.csv')
    if not files:
        return float('nan')
    rows = [z for z in csv.reader(open(files[0])) if len(z) == 3]
    starts = [i for i, z in enumerate(rows)
              if z[0] in ('1000', '1000.0') and z[1] in ('1000', '1000.0')]
    if starts:
        rows = rows[starts[-1] + 1:]
    else:
        rows = [z for z in rows if z[0] not in ('1000', '1000.0')]
    rows = [[float(x) for x in z] for z in rows]
    return float(np.mean([z[0] for z in rows[-10:]])) if rows else float('nan')


def mcnemar(cache_a, cache_b):
    """Exact two-sided binomial McNemar test on fused predictions."""
    from scipy.stats import binomtest
    a, b = np.load(cache_a, allow_pickle=True), np.load(cache_b, allow_pickle=True)
    ids_a, ids_b = a['sample_ids'], b['sample_ids']
    if not (len(ids_a) == len(ids_b) and np.all(ids_a == ids_b)):
        pos_b = {s: i for i, s in enumerate(ids_b)}
        idx_a = [i for i, s in enumerate(ids_a) if s in pos_b]
        idx_b = [pos_b[s] for s in ids_a[idx_a]]
        oa, ya = a['O'][idx_a], a['Y'][idx_a]
        ob, yb = b['O'][idx_b], b['Y'][idx_b]
        assert np.array_equal(ya, yb), 'label mismatch between caches'
    else:
        oa, ob, ya = a['O'], b['O'], a['Y']
    ca, cb = oa.argmax(1) == ya, ob.argmax(1) == ya
    n01 = int(np.sum(~ca & cb))   # A wrong, B right
    n10 = int(np.sum(ca & ~cb))   # A right, B wrong
    n = n01 + n10
    p = float(binomtest(min(n01, n10), n, 0.5, alternative='two-sided').pvalue) if n > 0 else 1.0
    print('McNemar (exact two-sided binomial): {} vs {}'.format(
        os.path.basename(cache_a), os.path.basename(cache_b)))
    print('  A right / B wrong: {}   A wrong / B right: {}   p = {:.6f}'.format(n10, n01, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pattern', help='glob under outputs/ selecting run directories')
    ap.add_argument('--dataset', choices=['CREMAD', 'AVE', 'KineticSound'])
    ap.add_argument('--frames', type=int, default=3)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--split', default='test', choices=['test', 'val'])
    ap.add_argument('--save', action='store_true')
    ap.add_argument('--checkpoint', help='explicit checkpoint path; requires exactly one matching run')
    ap.add_argument('--compare', nargs=2, metavar=('CACHE_A', 'CACHE_B'),
                    help='run a paired McNemar test on two saved caches instead of evaluating')
    args = ap.parse_args()
    if args.compare:
        mcnemar(*args.compare)
        return
    if not args.pattern or not args.dataset:
        ap.error('--pattern and --dataset are required unless --compare is used')
    run_dirs = sorted(glob.glob('outputs/' + args.pattern))
    if args.checkpoint is not None and (len(run_dirs) != 1 or not os.path.isdir(run_dirs[0])):
        ap.error('--checkpoint requires --pattern to match exactly one run directory')
    os.makedirs('outputs/cache', exist_ok=True)
    print('  {:34s} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}'.format(
        'run', 'audio', 'visual', 'raw', 'macroF1', 'a_norm', 'oracle', 'P(>=1)', 'r', 'n', 'last10'))
    print('  ' + '-' * 110)
    grid = np.linspace(0, 1, 401)
    n_classes = {'CREMAD': 6, 'KineticSound': 34, 'AVE': 28}[args.dataset]
    for rd in run_dirs:
        if not glob.glob(rd + '/*.pth'):
            continue
        name = os.path.basename(rd)
        try:
            collected = collect(rd, args.dataset, args.frames, args.batch_size, args.split,
                                args.checkpoint, return_sample_ids=args.save)
            A, V, O, Y, ck = collected[:5]
            sample_ids = collected[5] if args.save else None
            r = np.linalg.norm(A, axis=1).mean() / np.linalg.norm(V, axis=1).mean()
            an = 1.0 / (1.0 + r * r)
            oracle = max(acc(k * A + (1 - k) * V, Y) for k in grid)
            ca, cv = A.argmax(1) == Y, V.argmax(1) == Y
            ceiling = 1.0 - float(np.mean(~ca & ~cv))
            last10 = read_last10(rd)
            print('  {:34s} {:>7.4f} {:>7.4f} {:>7.4f} {:>7.4f} {:>7.4f} {:>7.4f} {:>7.4f} {:>7.3f} {:>7d} {:>7.4f}'.format(
                name, acc(A, Y), acc(V, Y), acc(O, Y), macro_f1(O, Y, n_classes), acc(an * A + (1 - an) * V, Y),
                oracle, ceiling, r, len(Y), last10), flush=True)
            print('    checkpoint: {}'.format(os.path.basename(ck)))
            if args.save:
                cache_name = name if args.split == 'test' else name + '_' + args.split
                np.savez('outputs/cache/' + cache_name + '.npz', A=A, V=V, O=O, Y=Y, r=r,
                         sample_ids=sample_ids, checkpoint=ck)
        except Exception as exc:
            print('  {:34s} ERROR: {}'.format(name, str(exc)[:100]), flush=True)


if __name__ == '__main__':
    main()
