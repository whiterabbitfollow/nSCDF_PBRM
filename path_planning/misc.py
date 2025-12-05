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


import tqdm
import trimesh
from torch.nn import Linear

import numpy as np
from numba import jit



@jit(nopython=True)
def sdf_compute(X, W_0, W_1, W_2, W_3, b_0, b_1, b_2, b_3):
    h = X
    h = np.maximum(W_0 @ h + b_0, 0.0)
    h = np.maximum(W_1 @ h + b_1, 0.0)
    h = np.maximum(W_2 @ h + b_2, 0.0)
    return W_3 @ h + b_3


def extract_nn_weights(model):
    Ws, Bs = [], []
    for net in model.net:
        if isinstance(net, Linear):
            W = net.weight.cpu().detach().numpy().astype(np.float64)
            B = net.bias.cpu().detach().numpy().astype(np.float64)[:, None]
            Ws.append(W)
            Bs.append(B)
    return Ws, Bs




def compute_cspace_mesh(
        sdf,
        pitch=0.1,
        batch_size=None,
        nr_points=32,
        grid_l_u=None,
        verbose=False,
        mcube_trans_scale=None,
        pad_confs=None
):
    G = nr_points
    if grid_l_u is None:
        q = np.linspace(-np.pi, np.pi, G)
        qs = np.stack(np.meshgrid(q, q, q, indexing="ij"), axis=-1).reshape(-1, 3)
    else:
        M = grid_l_u.shape[1]
        q = np.linspace(grid_l_u[0], grid_l_u[1], G)
        qs = np.stack(np.meshgrid(*q.T, indexing="ij"), axis=-1).reshape(-1, 3)
    if pad_confs is not None:
        qs = np.c_[qs, pad_confs[None].repeat(qs.shape[0], axis=0)]
    if batch_size is None:
        sdistance = sdf(qs)
    else:
        M = qs.shape[-1]
        qs = qs.reshape((-1, batch_size, M))
        if verbose:
            tbar = tqdm.tqdm(qs, desc="Computing C-space")
        else:
            tbar = qs
        sdistance = np.hstack([sdf(qs_) for qs_ in tbar])
        qs = qs.reshape((-1, M))
    mask = sdistance < 0
    qs_c = qs[mask][:, :3]
    if mcube_trans_scale is not None:
        trans, scale = mcube_trans_scale
        qs_c = (qs_c - trans) / scale
    mcubes = trimesh.voxel.ops.points_to_marching_cubes(qs_c, pitch=pitch)
    return mcubes



def interpolate_equidistant_with_waypoints(path, nr_interp):
    dist = np.linalg.norm(path[1:] - path[:-1], axis=1)
    dist_acc = np.cumsum(dist)
    s = dist_acc / dist_acc[-1]
    s = np.append(s[::-1], 0)[::-1]
    M = nr_interp - path.shape[0]
    if M > 0:
        s_interp = np.linspace(0, 1, M, endpoint=False)
        indxs = np.searchsorted(s_interp, s)
        s_interp = np.insert(s_interp, indxs, s)
        s_interp = np.unique(s_interp)
    else:
        raise RuntimeError("Too few points")
    path_interp = np.vstack([np.interp(s_interp, s, p) for p in path.T]).T
    return path_interp


def interpolate_equidistant_fixed_points(path, nr_points):
    dist = np.linalg.norm(path[1:] - path[:-1], axis=1)
    dist_acc = np.cumsum(dist)
    s = np.r_[0, dist_acc]
    s_interp = np.linspace(0, dist_acc[-1], nr_points)
    path_interp = np.vstack([np.interp(s_interp, s, p) for p in path.T]).T
    return path_interp