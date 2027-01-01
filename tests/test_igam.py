# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Offline CPU tests for IGAM: python -m unittest tests.test_igam -v."""

import copy
import math
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.cfg import get_cfg
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.nn.tasks import DetectionModel, OBBModel, PoseModel, SegmentationModel
from ultralytics.utils.igam import ClassMoments, IGAMAuxiliary


def make_aux(nc=3, dim=4, **overrides):
    """Construct a tiny feature space for comparison to analytical results."""
    hyp = get_cfg(
        overrides={
            "igam": True,
            "igam_warmup_epochs": 0,
            "igam_ramp_epochs": 0,
            "igam_min_samples": 2,
            **overrides,
        }
    )
    heads = nn.ModuleList([nn.Sequential(nn.Conv2d(dim, nc, 1))])
    return IGAMAuxiliary(heads, nc, hyp)


def make_batch():
    """Include two GTs and an empty image in the same batch."""
    return {
        "img": torch.rand(2, 3, 64, 64),
        "batch_idx": torch.tensor([0.0, 0.0]),
        "cls": torch.tensor([[0.0], [1.0]]),
        "bboxes": torch.tensor([[0.3, 0.3, 0.4, 0.4], [0.7, 0.7, 0.4, 0.4]]),
    }


class TestIGAM(unittest.TestCase):
    """Verify numerical results, gradients, isolation, compatibility and resume state."""

    @classmethod
    def setUpClass(cls):
        """Avoid excessive CPU threads in small tensor tests."""
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        """Restore thread settings for other test modules."""
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        """Keep initial weights and features reproducible."""
        torch.manual_seed(7)

    def test_config_validation(self):
        """Reject invalid switches, non-finite gains and out-of-range epoch settings."""
        self.assertTrue(get_cfg(overrides={"igam": True}).igam)
        for key, value in (
            ("igam", "yes"),
            ("igam_gain", -0.1),
            ("igam_gain", float("nan")),
            ("igam_scale", 0),
            ("igam_scale", float("inf")),
            ("igam_margin", -1),
            ("igam_warmup_epochs", -1),
            ("igam_ramp_epochs", -1),
            ("igam_min_samples", 1),
            ("igam_ema", 1.1),
        ):
            with self.subTest(key=key, value=value), self.assertRaises((ValueError, TypeError)):
                get_cfg(overrides={key: value})

    def test_covariance_equals_full_dataset(self):
        """Centered streaming statistics include the correction between independent means."""
        x = torch.randn(30, 4) + torch.tensor([3.0, -10.0, 20.0, 40.0])
        labels = torch.arange(30) % 3
        stream, block = ClassMoments(3, 4, x.device), ClassMoments(3, 4, x.device)
        stream.add(x[:7], labels[:7])
        stream.add(x[7:19], labels[7:19])
        block.add(x[19:], labels[19:])
        stream.merge(block)
        for cls in range(3):
            values = x[labels == cls].double()
            centered = values - values.mean(0)
            covariance = centered.T @ centered / len(values)
            torch.testing.assert_close(stream.mean[cls].double(), values.mean(0), atol=5e-6, rtol=1e-6)
            torch.testing.assert_close(stream.m2[cls].double() / stream.count[cls], covariance, atol=4e-6, rtol=1e-5)

    def test_distributed_moments(self):
        """Simulate reductions with two ranks having different class means."""
        left, right = ClassMoments(2, 4, "cpu"), ClassMoments(2, 4, "cpu")
        left.add(torch.randn(8, 4), torch.arange(8) % 2)
        right.add(torch.randn(10, 4) + 5, torch.arange(10) % 2)
        expected = copy.deepcopy(left)
        expected.merge(right)
        delta = right.mean - expected.mean
        remote = iter(
            [
                right.count,
                right.mean * right.count[:, None],
                right.m2 + delta.unsqueeze(2) * delta.unsqueeze(1) * right.count[:, None, None],
            ]
        )
        with patch("ultralytics.utils.igam.dist.is_initialized", return_value=True), patch(
            "ultralytics.utils.igam.dist.all_reduce", side_effect=lambda tensor: tensor.add_(next(remote))
        ):
            left.synchronize()
        torch.testing.assert_close(left.count, expected.count)
        torch.testing.assert_close(left.mean, expected.mean)
        torch.testing.assert_close(left.m2, expected.m2)

    def test_information_and_pairwise_margins(self):
        """Higher feature spread gives higher information; unknown pairs remain neutral."""
        aux = make_aux(igam_ema=0)
        low = torch.randn(12, 4)
        aux.local[0].add(torch.cat((low, low * 5, low[:2])), torch.tensor([0] * 12 + [1] * 12 + [2] * 2))
        aux.update()
        self.assertEqual(aux.ready.tolist(), [[True, True, False]])
        self.assertGreater(aux.information[0, 1], aux.information[0, 0])
        self.assertGreater(aux.margins[0, 1, 0], 0)
        self.assertEqual(aux.margins[0, 0, 1], 0)
        self.assertEqual(aux.margins[0, 2].sum(), 0)
        self.assertEqual(aux.margins[0, :, 2].sum(), 0)
        info = aux.information[0, :2]
        normalized = (info / (info.sum() * math.sqrt(2))).softmax(0) * 2 + 1
        torch.testing.assert_close(aux.margins[0, 1, 0], torch.log(normalized[1] / normalized[0]) / math.pi)
        centered = low - low.mean(0)
        eigenvalues = torch.linalg.eigvalsh(centered.T @ centered / len(low))
        expected = eigenvalues.clamp_min((1 - math.sqrt(4 / len(low))) ** 2).log1p().sum() / (2 * math.log(2))
        torch.testing.assert_close(aux.information[0, 0], expected)

    def test_sparse_history_and_state_roundtrip(self):
        """Sparse classes accumulate across epochs and restoring partial history gives the same next update."""
        original = make_aux()
        original.local[0].add(torch.randn(8, 4), torch.tensor([0] * 6 + [1] * 2))
        original.update()
        self.assertEqual(original.ready.tolist(), [[True, False, False]])
        self.assertEqual(original.pending[0].count[1], 2)
        state = original.state_dict()
        restored = make_aux()
        restored.load_state_dict(state)
        x, labels = torch.randn(6, 4), torch.tensor([0, 0, 0, 1, 1, 1])
        for aux in (original, restored):
            aux.local[0].add(x, labels)
            aux.update()
        self.assertEqual(original.epoch, restored.epoch)
        self.assertTrue(original.ready[0, 1])
        torch.testing.assert_close(original.information, restored.information)
        torch.testing.assert_close(original.margins, restored.margins)
        self.assertEqual(state["pending"][0]["m2"].dtype, torch.float32)

    def test_gt_representatives_and_ties(self):
        """Select one position per GT, resolving tied quality by the first candidate."""
        scores = torch.zeros(2, 3, 3)
        scores[:, :, 0] = torch.tensor([[0.1, 0.9, 0.8], [0.5, 0.5, 0.2]])
        b, a, q = IGAMAuxiliary.representatives(
            torch.ones(2, 3, dtype=torch.bool), torch.tensor([[0, 0, 1], [0, 0, 1]]), scores
        )
        self.assertEqual(b.tolist(), [0, 0, 1, 1])
        self.assertEqual(a.tolist(), [1, 2, 0, 2])
        torch.testing.assert_close(q, torch.tensor([0.9, 0.8, 0.5, 0.2]))

    def test_angular_loss_formula_and_gradients(self):
        """Compare to explicit acos/cos CE, rather than duplicating the cosine-addition implementation."""
        aux = make_aux(igam_gain=0.2)
        aux.information[0] = torch.tensor([1.0, 2.0, 6.0])
        aux.ready.fill_(True)
        aux.refresh_margins()
        x = torch.randn(1, 4, 1, 4, requires_grad=True)
        gt_idx = torch.tensor([[0, 0, 1, 2]])
        scores = torch.zeros(1, 4, 3)
        scores[0, torch.arange(4), torch.tensor([0, 0, 1, 2])] = torch.tensor([0.1, 0.8, 0.5, 0.3])
        result = aux([x], torch.ones(1, 4, dtype=torch.bool), gt_idx, scores, torch.arange(3).view(1, 3, 1))
        chosen = x.flatten(2).transpose(1, 2)[0, [1, 2, 3]].double()
        weight = aux.heads[0][-1].weight[:, :, 0, 0].double()
        cosine = F.linear(F.normalize(chosen), F.normalize(weight)).clamp(-1 + 1e-6, 1 - 1e-6)
        logits = (cosine.acos() + aux.margins[0].double()).clamp_max(math.pi).cos() * aux.hyp.igam_scale
        expected = (F.cross_entropy(logits, torch.arange(3), reduction="none") * torch.tensor([0.8, 0.5, 0.3])).sum()
        expected *= aux.gain / 1.6
        torch.testing.assert_close(result.double(), expected, rtol=2e-6, atol=2e-6)
        result.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum(), 0)
        self.assertGreater(aux.heads[0][-1].weight.grad.abs().sum(), 0)
        self.assertIsNone(aux.heads[0][-1].bias.grad)
        self.assertEqual(aux.local[0].count.tolist(), [1, 1, 1])

    def test_schedule_and_empty_foreground(self):
        """The gain uses completed epochs, and an empty batch returns a finite zero."""
        aux = make_aux(igam_warmup_epochs=2, igam_ramp_epochs=2, igam_gain=0.2)
        self.assertEqual(aux.gain, 0)
        aux.epoch = 2
        self.assertEqual(aux.gain, 0.1)
        aux.epoch = 3
        self.assertEqual(aux.gain, 0.2)
        result = aux(
            [torch.randn(2, 4, 1, 3)],
            torch.zeros(2, 3, dtype=torch.bool),
            torch.zeros(2, 3, dtype=torch.long),
            torch.zeros(2, 3, 3),
            torch.empty(2, 0, 1),
        )
        self.assertEqual(result, 0)
        self.assertEqual(aux.local[0].count.sum(), 0)

    def test_autocast_keeps_statistics_fp32(self):
        """Auxiliary math and covariance remain FP32 under external mixed precision."""
        aux = make_aux()
        feature = torch.randn(1, 4, 1, 2).bfloat16().requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = aux(
                [feature],
                torch.ones(1, 2, dtype=torch.bool),
                torch.tensor([[0, 1]]),
                torch.tensor([[[0.5, 0, 0], [0, 0.8, 0]]]),
                torch.tensor([[[0], [1]]]),
            )
        loss.backward()
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(aux.local[0].m2.dtype, torch.float32)
        self.assertTrue(torch.isfinite(feature.grad).all())

    def test_dual_branch_hbs_backward_and_validation(self):
        """The backbone and both classifiers receive gradients; HBS and validation cannot recount GTs."""
        model = DetectionModel("yolo26n.yaml", nc=3, verbose=False)
        model.args = get_cfg(overrides={"igam": True, "igam_warmup_epochs": 0, "igam_ramp_epochs": 0})
        head = model.model[-1]
        head.enable_reg_strip()
        head.enable_hbs(all_levels=True)
        batch = make_batch()
        loss, metrics = model(batch)
        criterion = model.criterion
        self.assertGreater(metrics["igam_loss"], 0)
        (backbone_grad,) = torch.autograd.grad(loss[-1], model.model[0].conv.weight, retain_graph=True)
        self.assertGreater(backbone_grad.abs().sum(), 0)
        loss.sum().backward()
        for heads in (head.cv3, head.one2one_cv3):
            gradients = [level[-1].weight.grad for level in heads]
            self.assertGreater(sum(grad.abs().sum() for grad in gradients), 0)
            self.assertTrue(all(torch.isfinite(grad).all() for grad in gradients))
        branches = (criterion.one2many, criterion.one2one)
        for branch in branches:
            self.assertEqual(sum(int(m.count.sum()) for m in branch.igam.local), 2)
        counts = [m.count.clone() for branch in branches for m in branch.igam.local]
        model.eval()
        with torch.no_grad():
            output = model(batch["img"])
            _, validation = model.loss(batch, output)
        self.assertEqual(validation["igam_loss"], 0)
        self.assertNotIn("cls_features", output[1]["one2one"])
        for before, after in zip(counts, [m.count for branch in branches for m in branch.igam.local]):
            torch.testing.assert_close(before, after)

    def test_zero_gain_preserves_original_losses_and_inference(self):
        """Statistics-only mode is numerically identical to the original detector path."""
        baseline = DetectionModel("yolo26n.yaml", nc=3, verbose=False)
        enabled = copy.deepcopy(baseline)
        baseline.args, enabled.args = get_cfg(), get_cfg(overrides={"igam": True, "igam_gain": 0})
        batch = make_batch()
        original, _ = baseline(batch)
        modified, _ = enabled(batch)
        torch.testing.assert_close(original, modified[:3], atol=0, rtol=0)
        self.assertEqual(modified[3], 0)
        baseline.eval()
        enabled.eval()
        with torch.no_grad():
            torch.testing.assert_close(baseline(batch["img"])[0], enabled(batch["img"])[0], atol=0, rtol=0)
            enabled.model[-1].export = True
            self.assertIsInstance(enabled(batch["img"]), torch.Tensor)

    def test_resume_trainer_restores_both_branches(self):
        """Use the real resume method to catch schedule initialization overwriting restored information."""
        model = DetectionModel("yolo26n.yaml", nc=3, verbose=False)
        model.args = get_cfg(overrides={"igam": True, "epochs": 20, "igam_warmup_epochs": 0})
        model(make_batch())
        model.criterion.update()
        model.criterion.update()
        state = model.criterion.igam_state_dict()
        trainer = BaseTrainer.__new__(BaseTrainer)
        trainer.model, trainer.args = model, model.args
        trainer.epochs, trainer.resume, trainer.ema = 20, True, None
        trainer.resume_training({"epoch": 1, "igam_state": state})
        self.assertEqual(trainer.start_epoch, 2)
        self.assertEqual(model.criterion.updates, 2)
        self.assertEqual(model.criterion.o2m, model.criterion.decay(2))
        for branch in ("one2many", "one2one"):
            aux = getattr(model.criterion, branch).igam
            self.assertEqual(aux.epoch, 2)
            for saved, live in zip(state[branch]["pending"], aux.pending):
                torch.testing.assert_close(saved["count"], live.count)
                torch.testing.assert_close(saved["m2"], live.m2)

    def test_oom_reset_retains_completed_history(self):
        """Retrying a failed epoch clears partial observations but not carried global history."""
        model = DetectionModel("yolo26n.yaml", nc=3, verbose=False)
        model.args = get_cfg(overrides={"igam": True})
        batch = make_batch()
        model(batch)
        model.criterion.update()
        pending = [m.count.clone() for b in (model.criterion.one2many, model.criterion.one2one) for m in b.igam.pending]
        model(batch)
        model.criterion.reset_igam_epoch()
        after = [m for b in (model.criterion.one2many, model.criterion.one2one) for m in b.igam.pending]
        for before, current in zip(pending, after):
            torch.testing.assert_close(before, current.count)
        self.assertEqual(
            sum(int(m.count.sum()) for b in (model.criterion.one2many, model.criterion.one2one) for m in b.igam.local),
            0,
        )

    def test_other_head_forward_signatures(self):
        """Opt-in Detect keywords must not be passed to Segment, Pose and OBB overrides."""
        for model_cls, yaml in (
            (SegmentationModel, "yolo26n-seg.yaml"),
            (OBBModel, "yolo26n-obb.yaml"),
            (PoseModel, "yolo26n-pose.yaml"),
        ):
            with self.subTest(task=yaml):
                model = model_cls(yaml, nc=3, verbose=False).eval()
                with torch.no_grad():
                    output = model(torch.rand(1, 3, 64, 64))
                self.assertIsInstance(output, tuple)

    def test_non_end2end_detector(self):
        """Standard single-head Detect also supports the auxiliary and its epoch update."""
        model = DetectionModel("yolo11n.yaml", nc=3, verbose=False)
        model.args = get_cfg(overrides={"igam": True, "igam_warmup_epochs": 0, "igam_ramp_epochs": 0})
        loss, metrics = model(make_batch())
        self.assertGreater(metrics["igam_loss"], 0)
        loss.sum().backward()
        model.criterion.update()
        self.assertEqual(model.criterion.igam.epoch, 1)


if __name__ == "__main__":
    unittest.main()
