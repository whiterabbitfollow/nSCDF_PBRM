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
import torch
from tensorboardX import SummaryWriter
from torch import optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader

import numpy as np


class EarlyStoppingGuard:

    def __init__(self, patience_cnt_max=10):
        self.loss_best = np.inf
        self.patience_cnt = 0
        self.patience_cnt_max = patience_cnt_max
        self.cnt = 0

    def step(self, loss):
        self.cnt += 1
        if loss < self.loss_best:
            self.loss_best = loss
            self.patience_cnt = 0
        else:
            self.patience_cnt += 1

    def run(self):
        return self.patience_cnt < self.patience_cnt_max


if torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"


BATCH_SIZE = int(2 ** 8)


def train_model(
        path_exp,
        data_set_cls,
        data_set_kwargs,
        model,
        num_workers=8
):

    loss_fn = torch.nn.MSELoss()
    dataset_train = data_set_cls(
        tag="train",
        **data_set_kwargs
    )
    dataloader_train = DataLoader(dataset_train, shuffle=True, batch_size=BATCH_SIZE, num_workers=num_workers)
    dataset_test = data_set_cls(
        tag="test",
        **data_set_kwargs
    )
    model = model.to(DEVICE)
    dataloader_test = DataLoader(dataset_test, shuffle=True, batch_size=BATCH_SIZE, num_workers=num_workers)
    opt = optim.Adam(model.parameters())
    scheduler = StepLR(opt, step_size=30, gamma=0.1)
    best_loss_test = np.inf
    with SummaryWriter(logdir=path_exp) as summary_writer:
        watcher = EarlyStoppingGuard(patience_cnt_max=30)
        while watcher.run():
            epoch = watcher.cnt
            loss_train, loss_t_train = run_train(
                epoch, model, dataloader_train, loss_fn, opt
            )
            loss_test, loss_t_test = run_test(
                epoch, model, dataloader_test, loss_fn
            )
            summary_writer.add_scalar("Train/Loss", loss_train, epoch)
            summary_writer.add_scalar("Test/Loss", loss_test, epoch)
            scheduler.step()
            watcher.step(loss_test)
            if loss_test < best_loss_test:
                print(f"New best_loss_test {loss_test : 0.6f} old {best_loss_test: 0.6f}")
                best_loss_test = loss_test
                torch.save(model.state_dict(), path_exp / f"model_best_test_loss.pth.tar")
            torch.save(model.state_dict(), path_exp / f"model_latest.pth.tar")


def run_train(epoch, model, dataloader_train, loss_fn, opt):
    tbar = tqdm.tqdm(dataloader_train)
    cnt = np.inf
    loss_acc = 0
    for cnt, (X, Y) in enumerate(tbar, 1):
        X_th = X.to(DEVICE).type(torch.float32)
        Y_pred = model(
            X_th
        ).ravel()
        Y_th = Y.ravel().to(DEVICE).type(torch.float32)
        loss = loss_fn(Y_pred, Y_th)
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_acc += loss.item()
        tbar.set_description(
            f"Epoch {epoch} [Train] "
            f"loss: {loss_acc/cnt: 0.6f} "
        )
    return loss_acc/cnt, loss_acc/cnt


def run_test(epoch, model, dataloader_test, loss_fn):
    cnt = np.inf
    loss_acc = 0
    with torch.no_grad():
        tbar = tqdm.tqdm(dataloader_test)
        for cnt, (X, Y) in enumerate(tbar, 1):
            X_th = X.to(DEVICE).type(torch.float32)
            Y_pred = model(
                X_th
            ).ravel()
            # Y_th = torch.concatenate([distance_th, torch.zeros(distance_th.shape[0])]).to(DEVICE).type(torch.float32)
            Y_th = Y.ravel().to(DEVICE).type(torch.float32)
            loss = loss_fn(Y_pred, Y_th)
            loss_acc += loss.item()
            tbar.set_description(
                f"Epoch {epoch} [Test] "
                f"loss: {loss_acc / cnt: 0.6f} "
            )
    return loss_acc/cnt, loss_acc/cnt
