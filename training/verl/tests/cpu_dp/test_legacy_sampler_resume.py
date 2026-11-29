# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exercise the real resume method with synthetic data and no model/GPU."""

import ast
import math
import os
import random
import tempfile
from collections import defaultdict
from collections.abc import Iterator, Sized
from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import Sampler
from torchdata.stateful_dataloader import StatefulDataLoader

VERL_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(os.environ.get("TEST_REPO_ROOT", VERL_ROOT.parents[1]))
sampler_path = REPO_ROOT / "training/verl/verl/utils/dataset/domain_weighted_sampler.py"
tree = ast.parse(sampler_path.read_text())
definitions = [
    node
    for node in tree.body
    if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    or (
        isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "DOMAIN_ORDER" for target in node.targets)
    )
]
namespace = dict(
    math=math,
    random=random,
    defaultdict=defaultdict,
    Iterator=Iterator,
    Sized=Sized,
    DictConfig=DictConfig,
    AbstractSampler=Sampler,
)
exec(compile(ast.Module(body=definitions, type_ignores=[]), str(sampler_path), "exec"), namespace)

trainer_path = VERL_ROOT / "verl/trainer/ppo/ray_trainer.py"
tree = ast.parse(trainer_path.read_text())
method = next(
    method
    for cls in tree.body
    if isinstance(cls, ast.ClassDef) and cls.name == "RayPPOTrainer"
    for method in cls.body
    if isinstance(method, ast.FunctionDef) and method.name == "_load_checkpoint"
)
resume_namespace = dict(os=os, torch=torch, Role=SimpleNamespace(Critic="critic"))
exec(compile(ast.Module(body=[method], type_ignores=[]), str(trainer_path), "exec"), resume_namespace)


class Frame(dict):
    column_names = ["domain"]


class SyntheticDataset:
    dataframe = Frame(domain=["math", "code", "if"] * 100)

    def __len__(self):
        return 300

    def __getitem__(self, index):
        return index


DATA_CONFIG = OmegaConf.create(
    {
        "train_batch_size": 10,
        "seed": 1,
        "domain_weights": {"math": 2, "code": 2, "if": 1},
        "sampler": {"class_name": "DomainWeightedSampler"},
    }
)


def make_loader():
    dataset = SyntheticDataset()
    sampler = namespace["DomainWeightedSampler"](dataset, DATA_CONFIG)
    return StatefulDataLoader(dataset, batch_size=10, sampler=sampler, num_workers=0, drop_last=True)


def batches(loader):
    while True:
        yield from loader


def test_resume(save_step):
    original = make_loader()
    stream = batches(original)
    for _ in range(save_step):
        next(stream)
    state = original.state_dict()
    expected = [next(stream) for _ in range(5)]
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / f"global_step_{save_step}"
        checkpoint.mkdir()
        torch.save(state, checkpoint / "data.pt")
        restored = make_loader()
        loads = []
        fake_trainer = SimpleNamespace(
            config=OmegaConf.create(
                {
                    "data": OmegaConf.to_container(DATA_CONFIG),
                    "trainer": {
                        "resume_mode": "resume_path",
                        "resume_from_path": str(checkpoint),
                        "del_local_ckpt_after_load": False,
                    },
                }
            ),
            actor_rollout_wg=SimpleNamespace(load_checkpoint=lambda *a, **k: loads.append((a, k))),
            use_critic=False,
            token_batching=False,
            train_dataloader=restored,
            _resolve_auto_resume_checkpoint_dir=lambda: tmp,
            _find_latest_resume_checkpoint=lambda folder: None,
            _normalize_checkpoint_path=lambda path: path,
            _resolve_checkpoint_file=lambda folder, name: str(Path(folder) / name),
        )
        resume_namespace["_load_checkpoint"](fake_trainer)
        resumed_stream = batches(restored)
        actual = [next(resumed_stream) for _ in range(5)]
        assert fake_trainer.global_steps == save_step
        assert len(loads) == 1 and loads[0][0][0] == str(checkpoint / "actor")
        assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))
        print(f"PASS legacy sampler resume at step {save_step}: next five batches match uninterrupted run")


if __name__ == "__main__":
    for step in (11, 41, 60, 65):
        test_resume(step)
