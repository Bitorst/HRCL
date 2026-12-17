"""Shared-weight late fusion used by HRCL.

A single linear head ``fc_out`` acts on the concatenated features.  Zeroing one
branch yields the unimodal logits, and the identity

    s_f = s_a + s_v - b

holds exactly for the fused output, which is the decomposition used by UR, CCS
and HRSR in the paper.
"""
import torch
import torch.nn as nn


class ConcatFusion_AUXI(nn.Module):
    """Late fusion with the zeroed-branch trick (raw-sum readout)."""

    def __init__(self, input_dim=1024, output_dim=100):
        super(ConcatFusion_AUXI, self).__init__()
        self.fc_out = nn.Linear(input_dim, output_dim)
        # The two buffers and ``fuse_log_s`` are retained so that checkpoints
        # trained with the original code base load unchanged.  In the raw-sum
        # readout used by the paper, ``fuse_on`` is 0 and neither the buffers
        # nor ``fuse_log_s`` enter the forward computation.
        self.register_buffer('fuse_alpha', torch.tensor(0.5))
        self.register_buffer('fuse_on', torch.tensor(0.0))
        self.fuse_log_s = torch.nn.Parameter(torch.tensor(1.6))

    def forward(self, x, y):
        x_out = self.fc_out(torch.cat((x, torch.zeros_like(y)), dim=1))
        y_out = self.fc_out(torch.cat((torch.zeros_like(x), y), dim=1))
        output = self.fc_out(torch.cat((x, y), dim=1))
        return x_out, y_out, output
