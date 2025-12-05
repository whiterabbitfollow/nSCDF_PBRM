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

import torch

from data.demo.cfg import OBS_DIMS, CONFIG_DIM
from learn.model import SCDFNet

path_root = pathlib.Path(__file__).parent

def load_model_from_exp_name(exp_name, hidden_dim=128, device="cpu"):
    model = SCDFNet(
        config_dim=CONFIG_DIM, obstacle_dim=OBS_DIMS, hidden_dim=hidden_dim
    )
    path_model = pathlib.Path(path_root / "runs" / exp_name / "model_best_test_loss.pth.tar")
    model.load_state_dict(
        torch.load(
            path_model,
            map_location=torch.device(device)
        ),
    )
    model.compile()
    return model
