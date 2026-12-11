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
(``scripts.nga_models.build_model``) and exercised with a random tensor.  The
fold ensemble is exercised through ``scripts.nga_models.build_fold_models``
(which loads the large files under ``models/model_{250,125}``, downloaded by CI per
``large_files.yml``) and ``ensemble.FoldEnsemble.forward_vol``.  FoldEnsemble's
voting and yes-voter-averaging logic is additionally pinned deterministically
with stub models.

CPU-only tests cover the checkpoint contract (the remapped fold state dict
must match the bundle model exactly, with the fitted segmentation head), the
``ensure_fold_weights`` download branches (mocked hub), the preprocessing
slice/normalization logic, and both inference configs' wiring.  The full-model
tests require a GPU (the model-zoo unit-test CI provides one); they are skipped
with a message when CUDA is unavailable.  Set ``BUNDLE_ROOT`` to test a bundle
checked out outside the default zoo repo layout.
"""

import os
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402  (must follow the CUBLAS_WORKSPACE_CONFIG default)
from monai.bundle import ConfigParser  # noqa: E402

BUNDLE_ROOT = os.environ.get(
    "BUNDLE_ROOT",
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "models", "retina_oct_nga_lht_classification_segmentation")
    ),
)

_BUNDLE_SCRIPTS = os.path.join(BUNDLE_ROOT, "scripts")
if _BUNDLE_SCRIPTS not in sys.path:
    sys.path.insert(0, _BUNDLE_SCRIPTS)

import nga_models  # noqa: E402
import nga_preprocess  # noqa: E402
from ensemble import FoldEnsemble  # noqa: E402
from load_weights import remap_flash_to_nonflash  # noqa: E402

GPU_REQUIRED_MSG = "requires a GPU (as provided by the model-zoo unit-test CI runners)"
VOLUME_SHAPE = (1, 1, 48, 256, 256)
FOLD_COUNT = 5

# Golden-value regression references for test_reference_fold_logits: per-fold
# classification logits and 8 evenly-spaced flattened segmentation-logit
# samples per class, for a seeded input (torch.manual_seed(0) ->
# torch.rand(VOLUME_SHAPE)), recorded on GPU from the verified pre-PR state.
# Compared against float logits with atol 1e-4 -- deliberately NOT against the
# uint8 TIFF, whose 1/255 rounding would hide sub-0.004 probability drift.
GOLDEN_FOLD_LOGITS = {
    "model_250": [
        {
            "cls": [-1.903031, -4.765623],
            "nga": [-1.645748, -1.596032, -1.596369, -1.59034, -1.610293, -1.597497, -1.58353, -1.597523],
            "lht": [-1.814081, -1.77433, -1.786503, -1.765539, -1.776706, -1.791824, -1.814405, -1.819236],
        },
        {
            "cls": [-2.960993, -4.992955],
            "nga": [-1.630985, -1.585346, -1.580192, -1.577974, -1.599803, -1.595108, -1.588644, -1.598351],
            "lht": [-1.820407, -1.766674, -1.78519, -1.772779, -1.785278, -1.799371, -1.814472, -1.800608],
        },
        {
            "cls": [-2.303868, -5.046728],
            "nga": [-1.622599, -1.575181, -1.577497, -1.577115, -1.595024, -1.586115, -1.565043, -1.577181],
            "lht": [-1.819228, -1.765188, -1.774274, -1.760606, -1.772293, -1.792642, -1.806951, -1.808741],
        },
        {
            "cls": [-3.645064, -6.863004],
            "nga": [-1.623524, -1.59556, -1.593859, -1.596683, -1.616969, -1.60686, -1.59023, -1.592336],
            "lht": [-1.809073, -1.77985, -1.795181, -1.776943, -1.792357, -1.81715, -1.81198, -1.829803],
        },
        {
            "cls": [-2.255794, -5.789351],
            "nga": [-1.624459, -1.587282, -1.584942, -1.581381, -1.603084, -1.595361, -1.578458, -1.58689],
            "lht": [-1.827047, -1.771762, -1.772723, -1.759397, -1.769171, -1.780147, -1.806114, -1.82831],
        },
    ],
    "model_125": [
        {
            "cls": [-8.852207, -3.188298],
            "nga": [-1.606887, -1.556433, -1.553211, -1.555327, -1.576765, -1.561729, -1.550005, -1.560329],
            "lht": [-1.778826, -1.740319, -1.752804, -1.736966, -1.747234, -1.764054, -1.782553, -1.799139],
        },
        {
            "cls": [-9.20518, -2.679141],
            "nga": [-1.63103, -1.571554, -1.568615, -1.56326, -1.589318, -1.586002, -1.578169, -1.589005],
            "lht": [-1.782329, -1.736415, -1.772465, -1.744402, -1.760893, -1.768083, -1.793339, -1.767342],
        },
        {
            "cls": [-9.615793, -4.506788],
            "nga": [-1.608468, -1.561119, -1.559254, -1.556343, -1.583939, -1.574369, -1.554463, -1.563442],
            "lht": [-1.774321, -1.741391, -1.761298, -1.740857, -1.758281, -1.771086, -1.794899, -1.787511],
        },
        {
            "cls": [-8.426914, -5.415353],
            "nga": [-1.602956, -1.569025, -1.576164, -1.570823, -1.594543, -1.595886, -1.567607, -1.563706],
            "lht": [-1.787663, -1.752494, -1.777544, -1.759894, -1.774525, -1.783141, -1.797415, -1.82157],
        },
        {
            "cls": [-10.199534, -5.218365],
            "nga": [-1.610379, -1.563306, -1.559356, -1.560333, -1.586237, -1.575053, -1.550997, -1.56045],
            "lht": [-1.779757, -1.732834, -1.746967, -1.730682, -1.738095, -1.750266, -1.793926, -1.797912],
        },
    ],
}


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
    def test_checkpoint_contract(self):
        """The distributed model_250 fold0 checkpoint, after the flash-key
        remap, loads into the bundle model with strict key-set equality, and
        its decoder head is the fitted one (non-zero bias; the training-time
        head had exactly zero bias)."""
        ckpt_path = os.path.join(BUNDLE_ROOT, "models", "model_250", "fold0.pth")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = remap_flash_to_nonflash(ckpt["model"])
        model = nga_models.build_model()
        self.assertEqual(set(state.keys()), set(model.state_dict().keys()))
        model.load_state_dict(state, strict=True)
        bias = model.state_dict()["decoder.head.bias"]
        self.assertGreater(float(bias.abs().max()), 0.01)

    def test_reference_fold_logits(self):
        """Golden-value regression: per-fold classification logits and sampled
        segmentation logits on a seeded random volume, for both variants.
        Runs with deterministic algorithms and the math SDPA backend so the
        recorded values are reproducible on a fixed torch/hardware combination
        (default backend selection alone drifts at the ~1e-4 level). Compares
        float logits (not the uint8 TIFF, whose 1/255 rounding would hide
        sub-0.004 probability drift) against GOLDEN_FOLD_LOGITS with atol
        1e-4."""
        torch.manual_seed(0)
        x = torch.rand(VOLUME_SHAPE, device="cuda")
        prev_cudnn_deterministic = torch.backends.cudnn.deterministic
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        try:
            for variant, expected_folds in GOLDEN_FOLD_LOGITS.items():
                fold_models = [
                    m.to("cuda") for m in nga_models.build_fold_models(os.path.join(BUNDLE_ROOT, "models", variant))
                ]
                self.assertEqual(len(fold_models), len(expected_folds))
                with torch.no_grad(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                    outputs = [m(x) for m in fold_models]
                for f, ((cls_logits, _emb, seg), exp) in enumerate(zip(outputs, expected_folds)):
                    for ci, name in enumerate(("nga", "lht")):
                        self.assertAlmostEqual(
                            float(cls_logits[0, ci]), exp["cls"][ci], delta=1e-4, msg=f"{variant} fold{f} cls {name}"
                        )
                        flat = seg[0, ci].flatten()
                        idx = torch.linspace(0, flat.numel() - 1, len(exp[name])).long()
                        for si, (vi, ei) in enumerate(zip(idx.tolist(), exp[name])):
                            self.assertAlmostEqual(
                                float(flat[vi]), ei, delta=1e-4, msg=f"{variant} fold{f} seg {name}[{si}]"
                            )
                del fold_models, outputs
        finally:
            torch.use_deterministic_algorithms(False)
            torch.backends.cudnn.deterministic = prev_cudnn_deterministic

    def test_ensure_fold_weights_noop_when_present(self):
        """With all five folds present and matching hashes, ensure_fold_weights
        returns without calling the downloader."""
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            variant_dir = os.path.join(tmp, "models", "model_250")
            os.makedirs(variant_dir)
            for i in range(FOLD_COUNT):
                open(os.path.join(variant_dir, f"fold{i}.pth"), "wb").close()
            empty_sha = hashlib.sha256(b"").hexdigest()
            expected = {f"models/model_250/fold{i}.pth": empty_sha for i in range(FOLD_COUNT)}
            with mock.patch("huggingface_hub.snapshot_download", side_effect=AssertionError("must not download")):
                self.assertEqual(nga_models.ensure_fold_weights(variant_dir, expected_hashes=expected), variant_dir)

    def test_ensure_fold_weights_downloads_missing(self):
        """With folds missing, ensure_fold_weights downloads them via the hub
        and verifies them against the expected hashes."""
        with tempfile.TemporaryDirectory() as tmp:
            variant_dir = os.path.join(tmp, "models", "model_250")
            os.makedirs(variant_dir)

            def fake_download(repo_id, local_dir, allow_patterns):
                for i in range(FOLD_COUNT):
                    with open(os.path.join(local_dir, "models", "model_250", f"fold{i}.pth"), "wb") as f:
                        payload = bytes([i]) + b"\x00" * 1024
                        f.write(payload)

            import hashlib

            import huggingface_hub

            with mock.patch.object(huggingface_hub, "snapshot_download", side_effect=fake_download):
                # expected hashes must match what the fake downloader writes for
                # the verification step to pass; write deterministic content and
                # derive the expected hashes from it.
                payloads = {}
                for i in range(FOLD_COUNT):
                    payloads[f"models/model_250/fold{i}.pth"] = bytes([i]) + b"\x00" * 1024
                expected = {k: hashlib.sha256(v).hexdigest() for k, v in payloads.items()}
                self.assertEqual(nga_models.ensure_fold_weights(variant_dir, expected_hashes=expected), variant_dir)
                for i in range(FOLD_COUNT):
                    self.assertTrue(os.path.exists(os.path.join(variant_dir, f"fold{i}.pth")))

    def test_ensure_fold_weights_raises_on_failed_download(self):
        """A downloader that produces no files raises RuntimeError."""
        with tempfile.TemporaryDirectory() as tmp:
            variant_dir = os.path.join(tmp, "models", "model_250")
            os.makedirs(variant_dir)
            import huggingface_hub

            with mock.patch.object(huggingface_hub, "snapshot_download", return_value=None):
                with self.assertRaises(RuntimeError):
                    nga_models.ensure_fold_weights(variant_dir, expected_hashes={})

    def test_ensure_fold_weights_raises_without_huggingface_hub(self):
        """When huggingface_hub is unavailable and folds are missing, the
        function raises RuntimeError with manual-download guidance."""
        with tempfile.TemporaryDirectory() as tmp:
            variant_dir = os.path.join(tmp, "models", "model_250")
            os.makedirs(variant_dir)
            with mock.patch.dict(sys.modules, {"huggingface_hub": None}):
                with self.assertRaises(RuntimeError) as ctx:
                    nga_models.ensure_fold_weights(variant_dir, expected_hashes={})
            self.assertIn("large_files.yml", str(ctx.exception))

    def test_select_slices_branches(self):
        """The depth handling: D==num_frames+1 drops the last slice;
        D>num_frames subsamples with linspace indices; D<num_frames pads by
        repeating the final slice."""
        from nga_preprocess import select_slices

        # D==49: drop the last slice.
        x49 = torch.arange(49, dtype=torch.float32).reshape(1, 49, 1, 1).expand(1, 49, 2, 2)
        self.assertTrue(torch.equal(select_slices(x49, 48), x49[:, :48]))
        # D>48: subsample with linspace indices.
        d = 97
        x97 = torch.arange(d, dtype=torch.float32).reshape(1, d, 1, 1).expand(1, d, 2, 2)
        idx = torch.linspace(0, d - 1, 48).long()
        self.assertTrue(torch.equal(select_slices(x97, 48), x97[:, idx]))
        # D<48: pad by repeating the final slice.
        x30 = torch.arange(30, dtype=torch.float32).reshape(1, 30, 1, 1).expand(1, 30, 2, 2)
        out30 = select_slices(x30, 48)
        self.assertEqual(tuple(out30.shape), (1, 48, 2, 2))
        self.assertTrue(torch.equal(out30[:, :30], x30))
        self.assertTrue(torch.equal(out30[:, 30:], x30[:, -1:].expand(1, 18, 2, 2)))

    def test_preprocess_vol_trilinear_shape(self):
        """preprocess_vol_trilinear returns (1, 48, 256, 256) for any input
        depth (monai Resized trilinear over the whole volume)."""
        vol = torch.rand(97, 64, 64)
        with mock.patch.object(nga_preprocess, "load_volume", return_value=vol):
            out = nga_preprocess.preprocess_vol_trilinear("unused.vol", 48, 256)
        self.assertEqual(tuple(out.shape), (1, 48, 256, 256))

    def test_configs_wiring(self):
        """Both shipped configs parse and wire the right components: model_250
        uses preprocess_vol and the model_250 checkpoint dir; model_125 uses
        preprocess_vol_trilinear and model_125; both drive ensemble.FoldEnsemble."""
        for cfg, sub, pre in (
            ("inference.json", "model_250", "nga_preprocess.preprocess_vol"),
            ("inference_model_125.json", "model_125", "nga_preprocess.preprocess_vol_trilinear"),
        ):
            parser = ConfigParser()
            parser.read_config(os.path.join(BUNDLE_ROOT, "configs", cfg))
            self.assertEqual(parser.get("preprocessing")["_target_"], "scripts." + pre)
            models_cfg = parser.get("models")
            self.assertEqual(models_cfg["_target_"], "scripts.nga_models.build_fold_models_on_device")
            self.assertIn(sub, models_cfg["models_dir"])
            self.assertEqual(parser.get("inference")["_target_"], "scripts.ensemble.FoldEnsemble")

    @unittest.skipUnless(torch.cuda.is_available(), GPU_REQUIRED_MSG)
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
        """For each checkpoint variant, build_fold_models loads the 5 folds
        (large files) and forward_vol returns 5 per-fold probs, 5 boolean
        votes and, when a class has the majority, yes-voter-averaged seg
        logits (48, 256, 256)."""
        for variant in ("model_250", "model_125"):
            fold_models = nga_models.build_fold_models(os.path.join(BUNDLE_ROOT, "models", variant))
            self.assertEqual(len(fold_models), 5)
            self.assertFalse(any(m.training for m in fold_models))
            fold_models = [m.to("cuda") for m in fold_models]
            out = FoldEnsemble(fold_models).forward_vol(torch.rand(VOLUME_SHAPE, device="cuda"))
            self.assertIn("has_positive", out)
            for name in ("nga", "lht"):
                self.assertEqual(len(out[name]["cls_probs"]), FOLD_COUNT)
                self.assertEqual(len(out[name]["votes"]), FOLD_COUNT)
                self.assertTrue(all(isinstance(v, bool) for v in out[name]["votes"]))
                self.assertEqual(out[name]["majority_yes"], sum(out[name]["votes"]) >= 3)
                if out[name]["majority_yes"]:
                    self.assertEqual(tuple(out[name]["ensemble_seg"].shape), (48, 256, 256))
                else:
                    self.assertIsNone(out[name]["ensemble_seg"])
            del fold_models
            torch.cuda.empty_cache()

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
