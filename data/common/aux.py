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

import pathlib

import numpy as np
from sklearn.model_selection import train_test_split


def compile_data_set(path_root : pathlib.Path, data_name):
    dists_all = []
    dims_all = []
    path_seeds = path_root / "seeds"
    path_data_set = path_root / "data_set"
    path_data_set.mkdir(exist_ok=True, parents=True)
    for p_f in list(path_seeds.glob(f"**/{data_name}.npy")):
        p_seed = p_f.parent
        if not (p_seed / f"dims.npy").exists():
            continue
        dists = np.load(p_f)
        dims = np.load(p_seed / f"dims.npy")
        dists_all.append(dists)
        dims_all.append(dims.ravel()[None])

    dists_all = np.stack(dists_all)
    M, N, L = dists_all.shape
    dims_all = np.vstack(dims_all)
    dims_all = np.repeat(dims_all, repeats=N, axis=0)

    D = np.c_[dims_all, dists_all.reshape((M * N, L))]
    D_train, D_test = train_test_split(D, train_size=0.9)
    (path_data_set / data_name).mkdir(exist_ok=True, parents=True)
    np.save(path_data_set / data_name / "D_train.npy", D_train)
    np.save(path_data_set / data_name / "D_test.npy", D_test)
