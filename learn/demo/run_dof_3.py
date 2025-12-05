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
import os
import numpy as np

from torch.utils.data import TensorDataset
import torch

from data.demo.cfg import OBS_DIMS, CONFIG_DIM
from learn.model import SCDFNet
from data.demo import PATH_DATA_DATA_SET
from learn.run import train_model

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

dims_dim = OBS_DIMS
config_dim = CONFIG_DIM
f_name = f"data_dof_{config_dim}"

data_set_train = np.load(PATH_DATA_DATA_SET / f_name / "D_train.npy")
data_set_test = np.load(PATH_DATA_DATA_SET / f_name / "D_test.npy")

# TODO: add skipp connections

def make_data_set(tag, **kwargs):
    if tag == "train":
        return TensorDataset(torch.Tensor(data_set_train[:, :-1]), torch.Tensor((data_set_train[:, -1])))
    else:
        return TensorDataset(torch.Tensor(data_set_test[:, :-1]), torch.Tensor(data_set_test[:, -1]))


hidden_dim = 128
PATH_ROOT = pathlib.Path(__file__).parent
path_run = PATH_ROOT / "runs" / f"vanilla_dof_{config_dim}_{hidden_dim}"
path_run.mkdir(exist_ok=True, parents=True)
print("Starting training...")
model = SCDFNet(
    config_dim=config_dim, obstacle_dim=dims_dim, hidden_dim=hidden_dim
)
train_model(
    path_run,
    model=model,
    data_set_cls=make_data_set,
    data_set_kwargs=dict(data_set_dir="")
)
