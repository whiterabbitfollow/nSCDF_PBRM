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


import os

from torch.utils.data import TensorDataset
import torch
import numpy as np

from learn.model import SCDFNet
from learn.run import train_model


def train_models(path_root, path_data_set, dims_dim = 3, config_dim = 3, hidden_dim=128, cuda_device_nr="0"):
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda_device_nr
    f_name = f"data_dof_{config_dim}"
    data_set_train = np.load(path_data_set / f_name / "D_train.npy")
    data_set_test = np.load(path_data_set / f_name / "D_test.npy")
    def make_data_set(tag, **kwargs):
        if tag == "train":
            return TensorDataset(torch.Tensor(data_set_train[:, :-1]), torch.Tensor((data_set_train[:, -1])))
        else:
            return TensorDataset(torch.Tensor(data_set_test[:, :-1]), torch.Tensor(data_set_test[:, -1]))
    path_run = path_root / "runs" / f"vanilla_dof_{config_dim}_{hidden_dim}"
    path_run.mkdir(exist_ok=True, parents=True)
    model = SCDFNet(
        obstacle_dim=dims_dim, config_dim=config_dim, hidden_dim=hidden_dim
    )
    train_model(
        path_run,
        model=model,
        data_set_cls=make_data_set,
        data_set_kwargs=dict(data_set_dir="")
    )
