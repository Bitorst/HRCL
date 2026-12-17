"""Two-branch audio-visual classifier with a shared linear readout (HRCL)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import resnet18_weight
from .fusion_modules import ConcatFusion_AUXI


class AVClassifier_AUXI_Weight(nn.Module):
    def __init__(self, args):
        super(AVClassifier_AUXI_Weight, self).__init__()

        if args.dataset == 'KineticSound':
            n_classes = 34
        elif args.dataset == 'CREMAD':
            n_classes = 6
        elif args.dataset == 'AVE':
            n_classes = 28
        else:
            raise NotImplementedError('Incorrect dataset name {}'.format(args.dataset))

        if args.fusion_method != 'concat':
            raise NotImplementedError('HRCL uses concat late fusion only')
        self.fusion_module = ConcatFusion_AUXI(output_dim=n_classes)

        if args.modality != 'full':
            raise NotImplementedError('HRCL trains the full two-branch model')
        self.audio_net = resnet18_weight(modality='audio', args=args)
        self.visual_net = resnet18_weight(modality='visual', args=args)

        self.modality = args.modality
        self.args = args

    def forward(self, audio, visual):
        a = self.audio_net(audio)  # only feature
        v = self.visual_net(visual)

        (_, C, H, W) = v.size()
        B = a.size()[0]
        v = v.view(B, -1, C, H, W)
        v = v.permute(0, 2, 1, 3, 4)

        a = F.adaptive_avg_pool2d(a, 1)
        v = F.adaptive_avg_pool3d(v, 1)

        a = torch.flatten(a, 1)
        v = torch.flatten(v, 1)

        a_out, v_out, out = self.fusion_module(a, v)
        return out, a_out, v_out


def make_av_model(args):
    return AVClassifier_AUXI_Weight(args)
