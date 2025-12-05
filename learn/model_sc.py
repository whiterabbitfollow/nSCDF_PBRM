# Copyright (c) 2025, ABB Schweiz AG
# All rights reserved.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
# THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


import torch
import torch.nn as nn

import numpy as np


class ScSCDFNet(nn.Module):

    def __init__(
            self,
            config_dim,
            hidden_dim=256,
            nr_layers=3,
            dropouts=None
    ):
        feature_dim = config_dim
        self.config_dim = config_dim
        dims = [feature_dim, ] + [hidden_dim] * nr_layers + [1]
        layer_dims = list(zip(dims[:-1], dims[1:]))
        layers = []
        dropouts = dropouts or []
        for i, (dim_in, dim_out) in enumerate(layer_dims):
            layers.append(nn.Linear(dim_in, dim_out))
            if i < len(dropouts):
                dropout_frac = dropouts[i]
                layers.append(nn.Dropout(dropout_frac))
            if i + 1 < len(layer_dims):
                layers.append(nn.ReLU())
        super().__init__()
        self.net = nn.Sequential(
            *layers
        )

    def forward(self, X):
        return self.net(X)

    def sdf(self, qs):
        is_single = len(qs.shape) == 1
        if is_single:
            qs = qs.reshape(1, -1)
        X_th = torch.tensor(qs).type(torch.float32)
        with torch.no_grad():
            sdfs = self.forward(X_th).cpu().numpy().ravel()
        if is_single:
            return sdfs[0]
        else:
            return sdfs

    def compute_grad(self, qs, reduce=True, return_dists=False):
        X_q = torch.tensor(qs).type(torch.float32)
        X_q.requires_grad = True
        X = X_q
        sdists_obs = self.forward(X)     # TODO: add
        sdists, indxs_min = torch.min(sdists_obs, axis=0)
        grads, = torch.autograd.grad(sdists_obs.sum(), X_q)
        grads = grads.cpu().numpy()
        if return_dists:
            return grads, sdists.detach().cpu().numpy().ravel()
        else:
            return grads


if __name__ == "__main__":
    net = ScSCDFNet()
    print(net)