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
            "cls": [-1.732248, -3.690682],
            "nga": [
                -1.603775,
                -1.617666,
                -1.618399,
                -1.602219,
                -1.61072,
                -1.593566,
                -1.593651,
                -1.596448,
                -1.617061,
                -1.600841,
                -1.600332,
                -1.584994,
                -1.603715,
                -1.598383,
                -1.569351,
                -1.619607,
            ],
            "lht": [
                -1.810173,
                -1.809521,
                -1.783849,
                -1.753699,
                -1.747547,
                -1.787599,
                -1.78896,
                -1.742262,
                -1.778996,
                -1.782171,
                -1.836143,
                -1.796415,
                -1.764651,
                -1.778306,
                -1.740653,
                -1.8072,
            ],
        },
        {
            "cls": [-2.584215, -3.736985],
            "nga": [
                -1.599374,
                -1.608262,
                -1.604957,
                -1.594677,
                -1.603409,
                -1.598959,
                -1.596146,
                -1.5914,
                -1.607046,
                -1.591272,
                -1.606683,
                -1.593578,
                -1.588523,
                -1.584703,
                -1.562807,
                -1.613639,
            ],
            "lht": [
                -1.813248,
                -1.805065,
                -1.785818,
                -1.756019,
                -1.741501,
                -1.777409,
                -1.79572,
                -1.746606,
                -1.773142,
                -1.78228,
                -1.828605,
                -1.794451,
                -1.759211,
                -1.775187,
                -1.736906,
                -1.785083,
            ],
        },
        {
            "cls": [-1.434404, -3.644355],
            "nga": [
                -1.5971,
                -1.598804,
                -1.600077,
                -1.593858,
                -1.6004,
                -1.583701,
                -1.577091,
                -1.591865,
                -1.611476,
                -1.593032,
                -1.587946,
                -1.574214,
                -1.588629,
                -1.592481,
                -1.570287,
                -1.610463,
            ],
            "lht": [
                -1.8146,
                -1.807457,
                -1.78782,
                -1.750738,
                -1.746948,
                -1.788027,
                -1.789222,
                -1.741483,
                -1.77846,
                -1.772997,
                -1.837601,
                -1.793734,
                -1.765517,
                -1.776932,
                -1.73465,
                -1.805424,
            ],
        },
        {
            "cls": [-3.246752, -5.229564],
            "nga": [
                -1.610355,
                -1.617903,
                -1.613785,
                -1.608693,
                -1.618245,
                -1.594482,
                -1.604948,
                -1.605895,
                -1.620205,
                -1.606487,
                -1.603995,
                -1.600027,
                -1.605907,
                -1.601547,
                -1.571942,
                -1.620236,
            ],
            "lht": [
                -1.810961,
                -1.81006,
                -1.787943,
                -1.752988,
                -1.752488,
                -1.803001,
                -1.79831,
                -1.738327,
                -1.774562,
                -1.778782,
                -1.849853,
                -1.793311,
                -1.758868,
                -1.772215,
                -1.74785,
                -1.799899,
            ],
        },
        {
            "cls": [-2.353189, -4.560455],
            "nga": [
                -1.597941,
                -1.60053,
                -1.606075,
                -1.591729,
                -1.596372,
                -1.579513,
                -1.584641,
                -1.576809,
                -1.603211,
                -1.586532,
                -1.579285,
                -1.577134,
                -1.594581,
                -1.590633,
                -1.560312,
                -1.605007,
            ],
            "lht": [
                -1.810341,
                -1.795191,
                -1.781437,
                -1.748972,
                -1.750015,
                -1.798562,
                -1.771938,
                -1.741081,
                -1.77535,
                -1.777217,
                -1.84327,
                -1.776859,
                -1.748146,
                -1.766356,
                -1.735708,
                -1.816508,
            ],
        },
    ],
    "model_125": [
        {
            "cls": [-8.282022, -3.814247],
            "nga": [
                -1.575047,
                -1.584434,
                -1.571262,
                -1.567299,
                -1.576473,
                -1.570454,
                -1.569175,
                -1.576251,
                -1.59003,
                -1.58555,
                -1.575165,
                -1.559293,
                -1.56989,
                -1.556022,
                -1.579437,
                -1.590538,
            ],
            "lht": [
                -1.771965,
                -1.768638,
                -1.740165,
                -1.709919,
                -1.715792,
                -1.762185,
                -1.735365,
                -1.692838,
                -1.735555,
                -1.741851,
                -1.809024,
                -1.744469,
                -1.714188,
                -1.727368,
                -1.709971,
                -1.772483,
            ],
        },
        {
            "cls": [-8.828267, -4.100088],
            "nga": [
                -1.601087,
                -1.608721,
                -1.599148,
                -1.579265,
                -1.589724,
                -1.597601,
                -1.587157,
                -1.583974,
                -1.594125,
                -1.581735,
                -1.597324,
                -1.583312,
                -1.582246,
                -1.568271,
                -1.578603,
                -1.610193,
            ],
            "lht": [
                -1.790966,
                -1.765837,
                -1.754735,
                -1.729614,
                -1.718827,
                -1.7563,
                -1.751486,
                -1.706341,
                -1.741534,
                -1.746166,
                -1.796168,
                -1.750669,
                -1.718932,
                -1.739449,
                -1.698163,
                -1.746669,
            ],
        },
        {
            "cls": [-9.018102, -5.139309],
            "nga": [
                -1.5911,
                -1.598642,
                -1.595107,
                -1.583297,
                -1.587166,
                -1.579261,
                -1.567431,
                -1.579422,
                -1.596316,
                -1.59351,
                -1.577632,
                -1.56317,
                -1.575864,
                -1.565666,
                -1.580617,
                -1.598082,
            ],
            "lht": [
                -1.772154,
                -1.777669,
                -1.768033,
                -1.733287,
                -1.716091,
                -1.748643,
                -1.757296,
                -1.703923,
                -1.74551,
                -1.747091,
                -1.798733,
                -1.752833,
                -1.725334,
                -1.736133,
                -1.692064,
                -1.764993,
            ],
        },
        {
            "cls": [-8.925257, -5.997669],
            "nga": [
                -1.582832,
                -1.603227,
                -1.590336,
                -1.588156,
                -1.59865,
                -1.586954,
                -1.585496,
                -1.578518,
                -1.606906,
                -1.599977,
                -1.597309,
                -1.580053,
                -1.590635,
                -1.568868,
                -1.579705,
                -1.606384,
            ],
            "lht": [
                -1.768674,
                -1.789044,
                -1.781474,
                -1.738595,
                -1.734213,
                -1.785449,
                -1.758703,
                -1.730397,
                -1.766828,
                -1.76932,
                -1.833002,
                -1.754594,
                -1.732675,
                -1.739737,
                -1.721215,
                -1.788753,
            ],
        },
        {
            "cls": [-10.253489, -5.734316],
            "nga": [
                -1.581037,
                -1.595998,
                -1.595195,
                -1.577928,
                -1.588749,
                -1.577048,
                -1.576276,
                -1.584685,
                -1.606868,
                -1.591008,
                -1.578842,
                -1.565344,
                -1.580032,
                -1.57207,
                -1.577455,
                -1.59256,
            ],
            "lht": [
                -1.780316,
                -1.757323,
                -1.747028,
                -1.711544,
                -1.709485,
                -1.753405,
                -1.732904,
                -1.671325,
                -1.734455,
                -1.732614,
                -1.803157,
                -1.735063,
                -1.703726,
                -1.726985,
                -1.685359,
                -1.770039,
            ],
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

    @unittest.skipUnless(torch.cuda.is_available(), GPU_REQUIRED_MSG)
    def test_reference_fold_logits(self):
        """Golden-value regression: per-fold classification logits and sampled
        segmentation logits on a seeded, structured random volume (a bright
        depth band swept across B-scans, so the seg maps vary spatially and a
        transposed decoder grid moves them far), for both variants.

        Runs with deterministic algorithms, the math SDPA backend, and TF32
        disabled (cudnn-conv and matmul ``fp32_precision`` set to ``ieee``):
        TF32's availability differs by GPU generation and would otherwise
        make the recorded values hardware-specific. Compares float logits
        (not the uint8 TIFF, whose 1/255 rounding would hide sub-0.004
        probability drift) against GOLDEN_FOLD_LOGITS with atol 1e-3 -- large
        enough to absorb cross-GPU/algorithm noise, still orders of magnitude
        below the 0.01-plus shifts that real defects (wrong LayerNorm eps,
        transposed grid, reordered qkv) produce.
        """
        torch.manual_seed(0)
        x = torch.rand(VOLUME_SHAPE)
        frames = VOLUME_SHAPE[2]
        for t in range(frames):
            row = 16 + int(200.0 * t / (frames - 1))
            x[0, 0, t, row : row + 6, :] += 0.8
        x = x.clamp(0.0, 1.0).to("cuda")
        prev = (
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.conv.fp32_precision,
            torch.backends.cuda.matmul.fp32_precision,
        )
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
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
                            float(cls_logits[0, ci]), exp["cls"][ci], delta=1e-3, msg=f"{variant} fold{f} cls {name}"
                        )
                        flat = seg[0, ci].flatten()
                        idx = torch.linspace(0, flat.numel() - 1, len(exp[name])).long()
                        for si, (vi, ei) in enumerate(zip(idx.tolist(), exp[name])):
                            self.assertAlmostEqual(
                                float(flat[vi]), ei, delta=1e-3, msg=f"{variant} fold{f} seg {name}[{si}]"
                            )
                del fold_models, outputs
        finally:
            torch.use_deterministic_algorithms(False)
            (
                torch.backends.cudnn.deterministic,
                torch.backends.cudnn.conv.fp32_precision,
                torch.backends.cuda.matmul.fp32_precision,
            ) = prev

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
