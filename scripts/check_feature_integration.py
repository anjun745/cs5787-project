"""CPU integration checks without licensed assets or CUDA extension imports.

Run from the repository root: python scripts/check_feature_integration.py
Load the real CageNet/Trainer methods through AST so their asset-heavy imports
and constructors are unnecessary. Unpooling and optimizer operations are real.
"""

import ast
import copy
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch as th
from torch import nn
from loguru import logger
from omegaconf import OmegaConf
from models.fsgs import unpool_gaussians
from dngaussian import global_local_depth_loss
from utils.loss_utils import l1_loss, ssim


def load_class(path, name, methods, bases):
    tree = ast.parse((ROOT / path).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    cls.bases = [ast.parse(b, mode="eval").body for b in bases]
    module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    scope = {"th": th, "nn": nn, "logger": logger,
             "fsgs_unpool_gaussians": unpool_gaussians}
    exec(compile(module, str(ROOT / path), "exec"), scope)
    return scope[name]


Cage = load_class("models/cage_net.py", "CageNet", {
    "_expanded_parameter", "prepare_for_checkpoint_state", "unpool_gaussians",
    "_refresh_active", "n_active", "prune", "_load_from_state_dict", "use_SHS",
}, ["nn.Module"])
Trainer = load_class("models/trainer.py", "Trainer", {
    "_replace_optimizer_parameter", "maybe_unpool",
}, [])


def gradient(tetras):
    return (tetras[:, 1:] - tetras[:, :1]).transpose(1, 2)


def make_cage(shs=False):
    model = Cage()
    model.name = "fixture"
    model.config = OmegaConf.create({"train": {"use_shs": shs}})
    geometry = nn.Module()
    tetra = th.tensor([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]])
    barys = th.tensor([[.7, .1, .1, .1], [.6, .2, .1, .1],
                       [.5, .1, .3, .1], [.4, .1, .1, .4]])
    rotations = th.tensor([[1., 0., 0., 0.]]).repeat(4, 1)
    for name, value in {
        "canonical_tetras": tetra, "barys": barys,
        "tetra_id": th.zeros(4, dtype=th.long),
        "init_points": th.einsum("nij,ni->nj", tetra.repeat(4, 1, 1), barys),
        "init_rotations": rotations,
        "canonical_gradient": th.linalg.inv(gradient(tetra)).repeat(4, 1, 1),
    }.items():
        geometry.register_buffer(name, value)
    geometry.cage = SimpleNamespace(gradient=gradient)
    model.geometry = geometry
    for name, value in {"colors_feat": th.arange(8.).reshape(4, 2),
                        "rotation": rotations, "scaling": th.zeros(4, 3)}.items():
        setattr(model, name, nn.Parameter(value.clone()))
    if shs:
        for name, shape in {"opacities": (4, 1), "features_dc": (4, 1, 3),
                            "features_rest": (4, 3, 3)}.items():
            setattr(model, name, nn.Parameter(th.ones(shape)))
    model.register_buffer("active_mask", th.ones(4, dtype=th.bool))
    model._refresh_active()
    return model


CFG = {"enabled": True, "knn_k": 2, "proximity_percentile": 0., "max_new_gaussians": 2}

tree = ast.parse((ROOT / "train.py").read_text())
loss_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "field_losses")
scope = {"th": th, "l1_loss": l1_loss, "ssim": ssim,
         "global_local_depth_loss": global_local_depth_loss}
exec(compile(ast.Module(body=[loss_fn], type_ignores=[]), "train.py", "exec"), scope)
field_losses = scope["field_losses"]


class IntegrationChecks(unittest.TestCase):
    def test_configs_and_syntax(self):
        for path in [ROOT / "train.py", ROOT / "evaluate.py",
                     *ROOT.glob("models/*.py"), ROOT / "utils/gaussian_unpooling.py"]:
            ast.parse(path.read_text(), filename=str(path))
        tags = set()
        for name in ("aist_quick", "aist_quick_fsgs", "aist_quick_corgs", "aist_quick_combined"):
            config = OmegaConf.load(ROOT / "configs" / (name + ".yml"))
            self.assertNotIn(config.train.tag, tags)
            tags.add(config.train.tag)
        combined = OmegaConf.load(ROOT / "configs/aist_quick_combined.yml")
        self.assertTrue(combined.train.fsgs.enabled)
        self.assertTrue(combined.cor_gs.enabled)
        self.assertGreater(combined.train.depth_weight, 0)

    def test_both_fields_receive_unchanged_depth_loss(self):
        th.manual_seed(17)
        frame = {"alpha": th.ones(1, 32, 32), "silhouette": th.ones(3, 32, 32),
                 "boundary_fg": th.zeros(1, 32, 32), "depth_prior": th.rand(1, 32, 32) + .1}
        config = OmegaConf.create({"train": dict(rgb_weight=10., vgg_weight=0., fme_weight=.0025,
            sil_weight=.5, bg_weight=0., blur_weight=0., lambda_dssim=.2,
            depth_weight=.001, depth_start=2, enable_vgg_from=-1)})
        predictions = [nn.Parameter(th.rand(1, 32, 32)) for _ in range(2)]
        total = 0
        for prediction in predictions:
            package = {"garment_pkg": {"optimizable_poses": None,
                       "frame_encoding": th.zeros(1), "scale_energy": th.zeros(1), "fm_energy": None},
                       "pred_image": th.zeros(3, 32, 32), "pred_silhouette": th.ones(3, 32, 32),
                       "blur_weights": None, "bg_color": th.zeros(3),
                       "gt_image": th.zeros(3, 32, 32), "pred_inv_depth": prediction}
            trainer = SimpleNamespace(fit=lambda frame: package)
            loss, logged, _ = field_losses(trainer, [frame], 2, config, None)
            expected = .001 * global_local_depth_loss(prediction, frame["depth_prior"], frame["alpha"] > .5)
            th.testing.assert_close(logged["depth_loss"], expected)
            total = total + loss
            # Disabled/warm-up depth supervision must not require a cached prior.
            no_depth = {k: v for k, v in frame.items() if k != "depth_prior"}
            _, logged, _ = field_losses(trainer, [no_depth], 1, config, None)
            self.assertEqual(logged["depth_loss"], 0)
        total.backward()
        for prediction in predictions:
            self.assertTrue(th.isfinite(prediction.grad).all())
            self.assertGreater(prediction.grad.abs().sum().item(), 0)

    def test_prune_expand_optimizer_and_checkpoint(self):
        for shs in (False, True):
            with self.subTest(shs=shs):
                model = make_cage(shs)
                trainer = Trainer()
                trainer.optimizer = th.optim.Adam(model.parameters(), lr=.001)
                sum(p.square().sum() for p in model.parameters()).backward()
                trainer.optimizer.step()
                trainer.optimizer.zero_grad()
                model.prune(th.tensor([False, True, False, False]))
                # A pruned parent must never contribute to new feature values.
                with th.no_grad():
                    model.colors_feat[1] = 10000.
                old = model.colors_feat
                momentum = trainer.optimizer.state[old]["exp_avg"].clone()
                replacements = model.unpool_gaussians(CFG)
                for previous, current in replacements:
                    trainer._replace_optimizer_parameter(previous, current)
                count = len(model.colors_feat)
                self.assertGreater(count, 4)
                self.assertEqual(len(model.active_mask), count)
                self.assertFalse(model.active_mask[1])
                self.assertTrue(model.active_mask[4:].all())
                self.assertLess(model.colors_feat[4:].abs().max().item(), 100.)
                state = trainer.optimizer.state[model.colors_feat]
                th.testing.assert_close(state["exp_avg"][:4], momentum)
                self.assertEqual(state["exp_avg"][4:].count_nonzero().item(), 0)
                self.assertNotIn(old, trainer.optimizer.state)
                # Actual Adam update after expansion must work at the new size.
                sum(p.square().sum() for p in model.parameters()).backward()
                trainer.optimizer.step()
                saved = copy.deepcopy(model.state_dict())
                restored = make_cage(shs)
                restored.prepare_for_checkpoint_state(saved, "")
                restored.load_state_dict(saved, strict=True)
                self.assertEqual(restored.n_active(), model.n_active())
                for key, value in model.state_dict().items():
                    th.testing.assert_close(restored.state_dict()[key], value)
                # Serialize and resume both weights and Adam state, then compare
                # the next optimization step against uninterrupted training.
                checkpoint = io.BytesIO()
                th.save((saved, trainer.optimizer.state_dict()), checkpoint)
                checkpoint.seek(0)
                weights, optimizer_state = th.load(checkpoint, weights_only=True)
                restored.load_state_dict(weights)
                resumed_optimizer = th.optim.Adam(restored.parameters(), lr=.001)
                resumed_optimizer.load_state_dict(optimizer_state)
                trainer.optimizer.zero_grad()
                for candidate, optimizer in ((model, trainer.optimizer), (restored, resumed_optimizer)):
                    sum(p.square().sum() for p in candidate.parameters()).backward()
                    optimizer.step()
                for live, resumed in zip(model.parameters(), restored.parameters()):
                    th.testing.assert_close(live, resumed)
                # FSGS-only historical checkpoints have expanded tensors, no mask.
                legacy = {k: v for k, v in saved.items() if k != "active_mask"}
                restored = make_cage(shs)
                restored.prepare_for_checkpoint_state(legacy, "")
                restored.load_state_dict(legacy, strict=True)
                self.assertEqual(restored.n_active(), count)

    def test_no_empty_garment_and_no_unpool_with_one_survivor(self):
        model = make_cage()
        model.prune(th.ones(4, dtype=th.bool))
        self.assertEqual(model.n_active(), 1)
        self.assertEqual(model.unpool_gaussians(CFG), [])

    def test_unpool_schedule_and_disable(self):
        model = make_cage()
        trainer = Trainer()
        trainer.is_eval = False
        trainer.model = SimpleNamespace(garments=[model])
        trainer.optimizer = th.optim.Adam(model.parameters())
        settings = dict(CFG, start_iteration=2, interval=2)
        trainer.config = SimpleNamespace(train=SimpleTrain(fsgs=settings, iterations=6))
        trainer.maybe_unpool(1)
        self.assertEqual(len(model.colors_feat), 4)
        trainer.maybe_unpool(2)
        self.assertGreater(len(model.colors_feat), 4)
        count = len(model.colors_feat)
        settings["enabled"] = False
        trainer.maybe_unpool(4)
        self.assertEqual(len(model.colors_feat), count)
        settings["enabled"] = True
        trainer.maybe_unpool(6)
        self.assertEqual(len(model.colors_feat), count)


class SimpleTrain(dict):
    __getattr__ = dict.__getitem__


if __name__ == "__main__":
    from dngaussian import test_losses

    print("PyTorch:", th.__version__, "CUDA:", th.cuda.is_available())
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(IntegrationChecks)
    suite.addTests(unittest.FunctionTestCase(getattr(test_losses, name))
                   for name in sorted(dir(test_losses)) if name.startswith("test_"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
