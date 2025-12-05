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

import multiprocessing
from functools import partial
import tqdm

from data.common.aux import compile_data_set


def run_multi_proc(cfg, runner_func, **runner_kwargs):
    p_seeds = cfg.PATH_SEEDS
    p_seeds.mkdir(exist_ok=True, parents=True)
    seeds = list(range(cfg.NR_SEEDS))
    runner_func_partial = partial(runner_func, p_seed_root=cfg.PATH_SEEDS, **runner_kwargs)
    with multiprocessing.Pool(cfg.MAX_NR_PARALLEL_PROCESS) as pool:
        for _ in tqdm.tqdm(pool.imap_unordered(runner_func_partial, seeds), total=len(seeds)):
            pass


def run_multi_proc_val(cfg, runner_func, **runner_kwargs):
    p_seeds = cfg.PATH_VAL_SEEDS
    p_seeds.mkdir(exist_ok=True, parents=True)
    seeds = list(range(cfg.NR_SEEDS, cfg.NR_SEEDS + 10))
    runner_func_partial = partial(runner_func,  p_seed_root=cfg.PATH_VAL_SEEDS, **runner_kwargs)
    with multiprocessing.Pool(cfg.MAX_NR_PARALLEL_PROCESS) as pool:
        for _ in tqdm.tqdm(pool.imap_unordered(runner_func_partial, seeds), total=len(seeds)):
            pass


def run_pipeline(cfg, instance_maker_func, data_name, make_val=True):
    run_multi_proc(cfg, instance_maker_func)
    if make_val:
        run_multi_proc_val(cfg, instance_maker_func)
    compile_data_set(path_root=cfg.PATH_ROOT, data_name=data_name)
