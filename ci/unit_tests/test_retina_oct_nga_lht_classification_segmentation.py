# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Unit tests for the retina_oct_nga_lht_classification_segmentation bundle.

Tensor-based only: no private data and no .vol files are used.  The multitask
network is instantiated through the bundle config's ``network_def``
(``nga_models.build_model``) and exercised with a random tensor.  The fold
ensemble is exercised through ``nga_models.build_fold_models`` (which loads the
large files under ``models/model_a``, downloaded by CI per ``large_files.yml``)
and ``ensemble.FoldEnsemble.forward_vol``.  FoldEnsemble's voting and
yes-voter-averaging logic is additionally pinned deterministically with stub
models.

The full-model tests require a GPU (the model-zoo unit-test CI provides one);
they are skipped with a message when CUDA is unavailable.  Set ``BUNDLE_ROOT``
to test a bundle checked out outside the default zoo repo layout.
"""

import os
import sys
import unittest

import torch
from monai.bundle import ConfigParser

BUNDLE_ROOT = os.environ.get(
    "BUNDLE_ROOT",
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "models", "retina_oct_nga_lht_classification_segmentation")
    ),
)

_BUNDLE_CODE = os.path.join(BUNDLE_ROOT, "code")
if _BUNDLE_CODE not in sys.path:
    sys.path.insert(0, _BUNDLE_CODE)

import nga_models  # noqa: E402
from ensemble import FoldEnsemble  # noqa: E402

GPU_REQUIRED_MSG = "requires a GPU (as provided by the model-zoo unit-test CI runners)"
VOLUME_SHAPE = (1, 1, 48, 256, 256)


class _StubFold(torch.nn.Module):
    """Minimal stand-in for one fold model with fixed class logits and seg
    logits filled with a per-fold constant, so FoldEnsemble's voting and
    yes-voter averaging can be checked deterministically."""

    def __init__(self, nga_prob, lht_prob, fill):
        super().__init__()
        self.nga_logit = torch.logit(torch.tensor(nga_prob)).item()
        self.lht_logit = torch.logit(torch.tensor(lht_prob)).item()
        self.fill = fill

    def forward(self, x):
        cls_logits = torch.tensor([[self.nga_logit, self.lht_logit]], device=x.device)
        cls_embedding = torch.zeros(1, 1024, device=x.device)
        seg_logits = torch.zeros(1, 2, 48, 256, 256, device=x.device)
        seg_logits[:, 0] = self.fill
        return cls_logits, cls_embedding, seg_logits


class TestNGALHTBundle(unittest.TestCase):
    def test_network_forward_output_shapes(self):
        """The config's network_def forward on a random (1, 1, 48, 256, 256)
        tensor returns cls logits (1, 2), cls embedding (1, 1024) and seg
        logits (1, 2, 48, 256, 256)."""
        parser = ConfigParser()
        parser.read_config(os.path.join(BUNDLE_ROOT, "configs", "inference.json"))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        network = parser.get_parsed_content("network_def").to(device)
        network.eval()
        x = torch.rand(VOLUME_SHAPE, device=device)
        with torch.no_grad():
            cls_logits, cls_embedding, seg_logits = network(x)
        self.assertEqual(tuple(cls_logits.shape), (1, 2))
        self.assertEqual(tuple(cls_embedding.shape), (1, 1024))
        self.assertEqual(tuple(seg_logits.shape), (1, 2, 48, 256, 256))

    @unittest.skipUnless(torch.cuda.is_available(), GPU_REQUIRED_MSG)
    def test_build_fold_models_and_fold_ensemble(self):
        """build_fold_models loads the 5 model_a folds (large files) and
        forward_vol returns 5 per-fold probs, 5 boolean votes and, when a
        class has the majority, yes-voter-averaged seg logits (48, 256, 256)."""
        fold_models = nga_models.build_fold_models(os.path.join(BUNDLE_ROOT, "models", "model_a"), apply_seg_heads=True)
        self.assertEqual(len(fold_models), 5)
        fold_models = [m.to("cuda") for m in fold_models]
        out = FoldEnsemble(fold_models).forward_vol(torch.rand(VOLUME_SHAPE, device="cuda"))
        self.assertIn("has_positive", out)
        for name in ("nga", "lht"):
            self.assertEqual(len(out[name]["cls_probs"]), 5)
            self.assertEqual(len(out[name]["votes"]), 5)
            self.assertTrue(all(isinstance(v, bool) for v in out[name]["votes"]))
            self.assertEqual(out[name]["majority_yes"], sum(out[name]["votes"]) >= 3)
            if out[name]["majority_yes"]:
                self.assertEqual(tuple(out[name]["ensemble_seg"].shape), (48, 256, 256))
            else:
                self.assertIsNone(out[name]["ensemble_seg"])

    def test_fold_ensemble_voting_and_averaging(self):
        """Deterministic FoldEnsemble contract with stub folds: majority is
        >= 3/5 votes, ensemble seg logits average the yes-voting folds only,
        and classes without a majority get None."""
        models = [_StubFold(0.9 if i < 3 else 0.1, 0.9 if i < 2 else 0.1, fill=i + 1) for i in range(5)]
        out = FoldEnsemble(models).forward_vol(torch.rand(VOLUME_SHAPE))
        self.assertTrue(out["has_positive"])
        self.assertEqual(out["nga"]["votes"], [True, True, True, False, False])
        self.assertEqual(out["lht"]["votes"], [True, True, False, False, False])
        self.assertTrue(out["nga"]["majority_yes"])
        self.assertFalse(out["lht"]["majority_yes"])
        self.assertEqual(len(out["nga"]["cls_probs"]), 5)
        self.assertEqual(tuple(out["nga"]["ensemble_seg"].shape), (48, 256, 256))
        self.assertAlmostEqual(out["nga"]["ensemble_seg"][0, 0, 0].item(), (1.0 + 2.0 + 3.0) / 3.0)
        self.assertIsNone(out["lht"]["ensemble_seg"])

    def test_fold_ensemble_no_majority(self):
        """With no class reaching 3/5 yes votes, has_positive is False and
        both ensemble seg outputs are None."""
        models = [_StubFold(0.1, 0.1, fill=i + 1) for i in range(5)]
        out = FoldEnsemble(models).forward_vol(torch.rand(VOLUME_SHAPE))
        self.assertFalse(out["has_positive"])
        for name in ("nga", "lht"):
            self.assertEqual(out[name]["votes"], [False] * 5)
            self.assertFalse(out[name]["majority_yes"])
            self.assertIsNone(out[name]["ensemble_seg"])


if __name__ == "__main__":
    unittest.main()
