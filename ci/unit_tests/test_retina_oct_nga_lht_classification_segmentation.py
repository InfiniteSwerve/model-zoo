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
(which loads the large files under ``models/model_250``, downloaded by CI per
``large_files.yml``; ``model_125`` is tested too when its separately hosted
checkpoints are present) and ``ensemble.FoldEnsemble.forward_vol``.
FoldEnsemble's voting and yes-voter seg-combination logic is additionally pinned
deterministically with stub models.

CPU-only tests cover the checkpoint contract (the remapped fold state dict
must match the bundle model exactly, with the trained segmentation head), the
local weight-presence check, probability-map clipping in the output writer, the
preprocessing slice/normalization logic, and the base config plus model_125
override-fragment wiring.
The full-model tests require a GPU (the model-zoo unit-test CI provides one);
they are skipped with a message when CUDA is unavailable.  Set ``BUNDLE_ROOT``
to test a bundle checked out outside the default zoo repo layout.
"""

import csv
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import tifffile
import torch
from monai.bundle import ConfigParser

BUNDLE_ROOT = os.environ.get(
    "BUNDLE_ROOT",
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "models", "retina_oct_nga_lht_classification_segmentation")
    ),
)

if BUNDLE_ROOT not in sys.path:
    sys.path.insert(0, BUNDLE_ROOT)

import scripts.nga_models as nga_models  # noqa: E402
import scripts.nga_preprocess as nga_preprocess  # noqa: E402
import scripts.visualize as visualize  # noqa: E402
from scripts.ensemble import FoldEnsemble  # noqa: E402
from scripts.load_weights import remap_flash_to_nonflash  # noqa: E402
from scripts.save_outputs import run_inference_and_save  # noqa: E402

GPU_REQUIRED_MSG = "requires a GPU (as provided by the model-zoo unit-test CI runners)"
VOLUME_SHAPE = (1, 1, 48, 256, 256)
FOLD_COUNT = 5

# Golden-value regression references for test_reference_fold_logits: per-fold
# classification logits and 8 evenly-spaced flattened segmentation-decoder
# output samples per class, for a seeded input (torch.manual_seed(0) ->
# torch.rand(VOLUME_SHAPE)), recorded on GPU from the released checkpoints with
# the gradient-trained segmentation heads.
# Compared against float decoder outputs with atol 1e-3 -- deliberately NOT
# against the uint8 TIFF, whose 1/255 rounding would hide sub-0.004 score drift.
GOLDEN_FOLD_LOGITS = {
    "model_250": [
        {
            "cls": [-1.732248, -3.690682],
            "nga": [
                -11.06687,
                -9.186292,
                -10.318081,
                -10.23807,
                -11.969833,
                -12.037485,
                -8.82545,
                -8.728237,
                -9.069033,
                -10.5944,
                -13.272415,
                -10.727073,
                -10.696516,
                -10.60901,
                -6.584287,
                -11.421704,
            ],
            "lht": [
                -8.584507,
                -9.027169,
                -7.342553,
                -6.862681,
                -8.626703,
                -10.700531,
                -10.243724,
                -5.649823,
                -9.293401,
                -8.980753,
                -12.32465,
                -8.984736,
                -7.941765,
                -8.13109,
                -7.847538,
                -9.817026,
            ],
        },
        {
            "cls": [-2.584215, -3.736985],
            "nga": [
                -7.462002,
                -7.833668,
                -7.886641,
                -8.540171,
                -9.829016,
                -9.121753,
                -7.251078,
                -7.671053,
                -6.752059,
                -8.654488,
                -10.011561,
                -8.743361,
                -7.820664,
                -8.014301,
                -6.156951,
                -7.797384,
            ],
            "lht": [
                -10.882896,
                -9.69659,
                -7.487786,
                -6.061255,
                -7.921593,
                -8.97602,
                -10.483817,
                -6.485655,
                -8.116167,
                -8.069368,
                -11.316658,
                -9.018766,
                -8.838718,
                -8.753161,
                -7.347418,
                -9.349348,
            ],
        },
        {
            "cls": [-1.434404, -3.644355],
            "nga": [
                -8.156721,
                -7.798864,
                -8.468677,
                -9.004508,
                -9.730718,
                -9.00553,
                -6.836367,
                -7.60877,
                -8.564548,
                -8.858817,
                -10.219474,
                -8.708429,
                -8.800957,
                -9.231887,
                -5.705122,
                -8.419627,
            ],
            "lht": [
                -9.588693,
                -8.872525,
                -6.894638,
                -5.702162,
                -7.500516,
                -9.900041,
                -9.82414,
                -4.372365,
                -8.324535,
                -7.533032,
                -12.086264,
                -8.532235,
                -7.508935,
                -7.710124,
                -5.352154,
                -8.956179,
            ],
        },
        {
            "cls": [-3.246752, -5.229564],
            "nga": [
                -8.199406,
                -7.566653,
                -7.841641,
                -8.320085,
                -9.38549,
                -9.067672,
                -7.066303,
                -8.393808,
                -7.445149,
                -8.334523,
                -9.909374,
                -7.878695,
                -7.584558,
                -8.647424,
                -7.736991,
                -8.588422,
            ],
            "lht": [
                -9.161153,
                -10.718562,
                -8.769306,
                -7.162586,
                -8.378125,
                -9.770498,
                -12.000568,
                -7.730349,
                -9.427831,
                -8.550867,
                -11.465619,
                -9.838077,
                -9.875739,
                -9.363883,
                -7.67437,
                -9.142395,
            ],
        },
        {
            "cls": [-2.353189, -4.560455],
            "nga": [
                -9.656759,
                -8.920316,
                -10.377325,
                -10.269051,
                -10.991211,
                -9.210656,
                -7.58045,
                -8.548554,
                -8.763968,
                -9.049572,
                -10.095352,
                -8.849719,
                -9.980915,
                -10.169741,
                -6.545326,
                -9.115803,
            ],
            "lht": [
                -8.378657,
                -8.2755,
                -7.536093,
                -6.747899,
                -8.61419,
                -10.710303,
                -9.683727,
                -4.460242,
                -8.206678,
                -8.578031,
                -12.429443,
                -8.373627,
                -8.216889,
                -7.745637,
                -5.285378,
                -8.892569,
            ],
        },
    ],
    "model_125": [
        {
            "cls": [-8.282022, -3.814247],
            "nga": [
                -6.798298,
                -5.97041,
                -5.621943,
                -6.00728,
                -7.530766,
                -7.492481,
                -5.172633,
                -7.433654,
                -5.045663,
                -6.714744,
                -8.512716,
                -6.545638,
                -6.761358,
                -5.98246,
                -3.512477,
                -7.413823,
            ],
            "lht": [
                -8.450005,
                -6.950335,
                -4.811982,
                -3.343628,
                -5.107244,
                -8.192449,
                -7.560234,
                -4.369757,
                -5.247135,
                -6.460983,
                -9.274652,
                -6.184574,
                -4.772737,
                -5.349321,
                -5.510719,
                -7.546459,
            ],
        },
        {
            "cls": [-8.828267, -4.100088],
            "nga": [
                -5.883262,
                -6.71619,
                -6.68094,
                -7.099216,
                -8.168086,
                -7.757499,
                -5.799419,
                -8.051214,
                -5.349935,
                -6.720186,
                -7.765107,
                -7.087907,
                -6.950387,
                -5.806232,
                -5.585237,
                -6.756476,
            ],
            "lht": [
                -12.239533,
                -7.920557,
                -6.681183,
                -4.374418,
                -6.585211,
                -9.031371,
                -9.409502,
                -4.225387,
                -6.692652,
                -7.064419,
                -10.45545,
                -8.029569,
                -6.973338,
                -6.605554,
                -5.746724,
                -7.654461,
            ],
        },
        {
            "cls": [-9.018102, -5.139309],
            "nga": [
                -4.683524,
                -5.428146,
                -5.551761,
                -6.125916,
                -6.397058,
                -5.239088,
                -3.73409,
                -5.688449,
                -5.590021,
                -6.051726,
                -5.948866,
                -5.206017,
                -5.477544,
                -5.759655,
                -3.015542,
                -6.266428,
            ],
            "lht": [
                -9.403972,
                -7.12059,
                -5.536056,
                -3.375755,
                -5.759239,
                -8.469064,
                -8.091677,
                -2.357658,
                -6.078391,
                -6.54204,
                -10.843916,
                -6.261228,
                -5.262323,
                -5.642586,
                -3.740805,
                -8.501933,
            ],
        },
        {
            "cls": [-8.925257, -5.997669],
            "nga": [
                -2.544309,
                -3.224117,
                -3.443526,
                -4.105899,
                -5.429447,
                -4.812567,
                -2.576562,
                -4.638933,
                -3.433228,
                -5.391015,
                -5.829445,
                -3.735471,
                -3.930406,
                -3.858661,
                -3.219054,
                -4.758215,
            ],
            "lht": [
                -10.262913,
                -9.296827,
                -6.656733,
                -5.773456,
                -7.174961,
                -10.797103,
                -11.229439,
                -7.004755,
                -8.161674,
                -8.093284,
                -12.739438,
                -8.697844,
                -7.856238,
                -7.78975,
                -6.540389,
                -9.662642,
            ],
        },
        {
            "cls": [-10.253489, -5.734316],
            "nga": [
                -7.02144,
                -6.732321,
                -7.354622,
                -7.323705,
                -8.175443,
                -6.669602,
                -6.044019,
                -7.738231,
                -6.286599,
                -6.849419,
                -7.334723,
                -6.48753,
                -7.445317,
                -6.673573,
                -4.297273,
                -6.584388,
            ],
            "lht": [
                -9.790186,
                -8.670892,
                -7.485078,
                -5.66962,
                -8.270675,
                -10.832246,
                -8.969038,
                -4.514296,
                -7.491873,
                -8.312609,
                -11.418637,
                -6.919946,
                -7.541937,
                -7.823787,
                -6.009251,
                -9.943846,
            ],
        },
    ],
}


class _StubFold(torch.nn.Module):
    """Minimal stand-in for one fold model with fixed class logits and seg
    decoder logits filled with a per-fold constant, so FoldEnsemble's voting
    and yes-voter seg combination can be checked deterministically."""

    def __init__(self, nga_prob, lht_prob, fill):
        super().__init__()
        self.nga_logit = torch.logit(torch.tensor(nga_prob)).item()
        self.lht_logit = torch.logit(torch.tensor(lht_prob)).item()
        self.fill = fill

    def forward(self, x):
        cls_logits = torch.tensor([[self.nga_logit, self.lht_logit]], device=x.device)
        cls_embedding = torch.zeros(1, 1024, device=x.device)
        seg_outputs = torch.zeros(1, 2, 48, 256, 256, device=x.device)
        seg_outputs[:, 0] = self.fill
        return cls_logits, cls_embedding, seg_outputs


MODEL250_FOLD0 = os.path.join(BUNDLE_ROOT, "models", "model_250", "fold0.pth")


class TestNGALHyperTClassificationBundle(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(MODEL250_FOLD0), "requires downloaded model_250 fold0 checkpoint")
    def test_checkpoint_contract(self):
        """The distributed model_250 fold0 checkpoint, after the flash-key
        remap, loads into the bundle model with strict key-set equality, and
        its decoder head is a trained one (non-zero bias)."""
        ckpt = torch.load(MODEL250_FOLD0, map_location="cpu", weights_only=True)
        state = remap_flash_to_nonflash(ckpt)
        model = nga_models.build_model()
        self.assertEqual(set(state.keys()), set(model.state_dict().keys()))
        model.load_state_dict(state, strict=True)
        bias = model.state_dict()["decoder.head.bias"]
        self.assertGreater(float(bias.abs().max()), 1e-3)

    @unittest.skipUnless(torch.cuda.is_available(), GPU_REQUIRED_MSG)
    def test_reference_fold_logits(self):
        """Golden-value regression: per-fold classification logits and sampled
        segmentation decoder outputs on a seeded, structured random volume (a
        bright depth band swept across B-scans, so the seg maps vary spatially
        and a transposed decoder grid moves them far), for both variants.

        Runs with deterministic algorithms, the math SDPA backend, and TF32
        disabled (cudnn-conv and matmul ``fp32_precision`` set to ``ieee``):
        TF32's availability differs by GPU generation and would otherwise
        make the recorded values hardware-specific. Compares float decoder
        outputs (not the uint8 TIFF, whose 1/255 rounding would hide sub-0.004
        score drift) against GOLDEN_FOLD_LOGITS with atol 1e-3 -- large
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
                variant_dir = os.path.join(BUNDLE_ROOT, "models", variant)
                if not os.path.isdir(variant_dir):
                    continue
                fold_models = [m.to("cuda") for m in nga_models.build_fold_models(variant_dir)]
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
        """With all five folds present (and no large_files.yml, as in a released
        bundle), ensure_fold_weights returns without reading any manifest."""
        with tempfile.TemporaryDirectory() as tmp:
            variant_dir = os.path.join(tmp, "models", "model_250")
            os.makedirs(variant_dir)
            for i in range(FOLD_COUNT):
                open(os.path.join(variant_dir, f"fold{i}.pth"), "wb").close()
            self.assertEqual(nga_models.ensure_fold_weights(variant_dir), variant_dir)

    def test_ensure_fold_weights_raises_when_missing(self):
        """Missing folds raise FileNotFoundError with download guidance."""
        with tempfile.TemporaryDirectory() as tmp:
            variant_dir = os.path.join(tmp, "models", "model_250")
            os.makedirs(variant_dir)
            with self.assertRaises(FileNotFoundError) as ctx:
                nga_models.ensure_fold_weights(variant_dir)
            self.assertIn("large_files.yml", str(ctx.exception))

    def test_check_input_path(self):
        """The run's initialize step rejects a missing input before loading weights."""
        parser = ConfigParser()
        parser.read_config(os.path.join(BUNDLE_ROOT, "configs", "inference.json"))
        self.assertIn("check_input_path(@input_vol_path)", parser.get("initialize")[0])
        with self.assertRaisesRegex(ValueError, "--input_vol_path"):
            nga_preprocess.check_input_path("")
        with self.assertRaises(FileNotFoundError):
            nga_preprocess.check_input_path("missing.vol")
        nga_preprocess.check_input_path(__file__)

    def test_build_fold_models_uses_given_network(self):
        """The folds are built from the configured network and hold their own weights."""
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(FOLD_COUNT):
                torch.save({"weight": torch.full((1, 2), float(i)), "bias": torch.zeros(1)}, f"{tmp}/fold{i}.pth")
            network = torch.nn.Linear(2, 1).train()
            models = nga_models.build_fold_models(tmp, network)
        self.assertIs(models[0], network)
        self.assertEqual([m.weight[0, 0].item() for m in models], [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertFalse(any(m.training for m in models))

    def test_select_slices_branches(self):
        """The depth handling: D==num_frames+1 drops the last slice;
        D>num_frames subsamples with linspace indices; D<num_frames pads by
        repeating the final slice."""
        select_slices = nga_preprocess.select_slices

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

    def test_source_bscans(self):
        """Model slices map back to source B-scans: exactly for the model_250
        slice handling, to the nearest one for the model_125 resize."""
        for depth in (25, 48, 49, 50, 97):
            volume = torch.arange(depth, dtype=torch.float32).reshape(1, depth, 1, 1)
            source, interpolated, padded = nga_preprocess.source_bscans(depth)
            self.assertTrue(torch.equal(nga_preprocess.select_slices(volume).flatten().long(), source))
            self.assertFalse(interpolated.any())
            self.assertEqual(int(padded.sum()), max(48 - depth, 0))

            # On a depth ramp the resize returns each slice's fractional position.
            ramp = volume.expand(1, depth, 4, 4)[0]
            position = nga_preprocess.preprocess_vol_trilinear("unused.vol", 48, 4, volume=ramp)[0, :, 0, 0]
            position = torch.as_tensor(position) * (depth - 1)
            source, interpolated, padded = nga_preprocess.source_bscans(depth, mode="trilinear")
            self.assertLessEqual(float((position - source).abs().max()), 0.5 + 1e-3)
            self.assertEqual(bool(interpolated.any()), depth != 48)
            self.assertFalse(padded.any())

    def _visualize(self, depth, hits, *extra):
        """Run visualize.main on a stub volume with nGA blobs on the model
        slices in ``hits``; returns (CSV rows, PNG names, grid panel labels)."""
        vol = mock.Mock()
        vol.oct = np.random.default_rng(0).integers(0, 255, (depth, 64, 64), dtype=np.uint8)
        vol.file_header = {"scaleX": 0.0116, "octSizeX": 512}
        seg = np.zeros((2, 48, 256, 256), dtype=np.uint8)
        seg[0, hits, 100:120, 100:116] = 240
        labels = []
        real_subplots = visualize.plt.subplots

        def spy(*args, **kwargs):
            fig, axes = real_subplots(*args, **kwargs)
            labels.append(axes)
            return fig, axes

        with tempfile.TemporaryDirectory() as tmp:
            tiff = os.path.join(tmp, "v_seg.tiff")
            tifffile.imwrite(tiff, seg, metadata={"axes": "CZYX"})
            argv = ["--vol", "v.vol", "--tiff", os.path.relpath(tiff), "--out", tmp, "--grid", *extra]
            with (
                mock.patch.object(nga_preprocess, "VolFile", return_value=vol),
                mock.patch.object(visualize.plt, "subplots", side_effect=spy),
            ):
                visualize.main(argv)
            with open(os.path.join(tmp, "v", "localization.csv")) as f:
                rows = list(csv.DictReader(f))
            pngs = sorted(p for p in os.listdir(os.path.join(tmp, "v", "bbox")) if p != "grid.png")
        return rows, pngs, [ax.get_xlabel() for ax in np.atleast_1d(labels[-1])]

    def test_visualize_reports_source_bscans(self):
        """The CSV and PNG names carry source B-scan numbers, and slices that
        only exist as padding are not reported."""
        rows, pngs, _ = self._visualize(97, [40])
        self.assertEqual(
            [(r["source_bscan"], r["interpolated"], r["model_slice"]) for r in rows], [("81", "False", "40")]
        )
        self.assertEqual(pngs, ["bscan_081_slice_40.png"])
        rows, _, _ = self._visualize(25, [24, 30, 47])
        self.assertEqual([r["source_bscan"] for r in rows], ["24"])
        rows, _, _ = self._visualize(97, [40], "--variant", "model_125")
        self.assertEqual([(r["source_bscan"], r["interpolated"]) for r in rows], [("81", "True")])

    def test_visualize_grid_shows_only_detections(self):
        """Grid panels come from the qualifying slices, also when these are sparse."""
        _, _, panels = self._visualize(49, [2, 3, 40, 41])
        self.assertEqual(panels, ["B-scan 2", "B-scan 3", "B-scan 40", "B-scan 41"])
        _, pngs, _ = self._visualize(49, [])
        self.assertEqual(pngs, [])

    def test_display_cutoffs_consistent(self):
        """The visualizer's cutoffs and the metadata operating points match the configs."""
        with open(os.path.join(BUNDLE_ROOT, "configs", "metadata.json")) as f:
            documented = json.load(f)["operating_points"]["segmentation"]
        for variant in ("model_250", "model_125"):
            cutoffs = visualize.load_display_cutoffs(BUNDLE_ROOT, variant)
            self.assertEqual({"nGA": cutoffs["nga"], "LHyperT": cutoffs["lht"]}, documented[variant])

    def test_normalize_minmax_constant(self):
        """A constant volume normalizes to zeros instead of dividing by zero."""
        out = nga_preprocess.normalize_minmax(torch.full((2, 2), 7.0))
        self.assertEqual(tuple(out.shape), (2, 2))
        self.assertEqual(float(out.abs().max()), 0.0)

    def test_preprocess_vol_trilinear_shape(self):
        """preprocess_vol_trilinear returns (1, 48, 256, 256) for any input
        depth (monai Resized trilinear over the whole volume)."""
        vol = torch.rand(97, 64, 64)
        with mock.patch.object(nga_preprocess, "load_volume", return_value=vol):
            out = nga_preprocess.preprocess_vol_trilinear("unused.vol", 48, 256)
        self.assertEqual(tuple(out.shape), (1, 48, 256, 256))

    def test_save_outputs_clips_ensemble_maps(self):
        """run_inference_and_save treats the ensemble maps as probability
        scores: it clips to [0, 1] as a safeguard, writes an all-zero map when
        a class has no majority, and prints the config-provided display
        cutoffs."""
        import contextlib
        import io

        seg = torch.full((1, 2, 2, 4, 4), 0.25)
        seg[0, 0, 0, 0, 0] = -0.5
        seg[0, 0, 0, 0, 1] = 1.2
        ensemble_out = {
            "has_positive": True,
            "shape": (2, 4, 4),
            "nga": {"cls_probs": [0.9] * 5, "votes": [True] * 5, "majority_yes": True, "ensemble_seg": seg[0, 0]},
            "lht": {"cls_probs": [0.1] * 5, "votes": [False] * 5, "majority_yes": False, "ensemble_seg": None},
        }

        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                run_inference_and_save(ensemble_out, tmp, "vol.vol", {"nga": 0.86, "lht": 0.69})
            self.assertIn("0.86", buf.getvalue())
            self.assertIn("0.69", buf.getvalue())
            out = tifffile.imread(os.path.join(tmp, "vol_seg.tiff"))
            self.assertEqual(out.shape, (2, 2, 4, 4))
            self.assertEqual(int(out[0, 0, 0, 0]), 0)
            self.assertEqual(int(out[0, 0, 0, 1]), 255)
            self.assertEqual(int(out[0, 1, 0, 0]), int(0.25 * 255))
            self.assertEqual(int(out[1].max()), 0)
            with open(os.path.join(tmp, "vol_cls.json")) as f:
                cls = json.load(f)
            self.assertTrue(cls["nga"]["majority_yes"])
            self.assertFalse(cls["lht"]["majority_yes"])

    def test_configs_wiring(self):
        """The base config wires model_250; the model_125 override fragment
        switches preprocessing, checkpoint dir, cutoffs, and output dir."""
        configs = [
            (["inference.json"], "model_250", "nga_preprocess.preprocess_vol", {"nga": 0.86, "lht": 0.69}),
            (
                ["inference.json", "model_125.json"],
                "model_125",
                "nga_preprocess.preprocess_vol_trilinear",
                {"nga": 0.85, "lht": 0.65},
            ),
        ]
        for cfg_files, sub, pre, cutoffs in configs:
            parser = ConfigParser()
            parser.read_config(f=[os.path.join(BUNDLE_ROOT, "configs", cfg) for cfg in cfg_files])
            self.assertEqual(parser.get("preprocessing")["_target_"], "scripts." + pre)
            self.assertEqual(parser.get("network_def")["_target_"], "scripts.nga_models.build_model")
            models_cfg = parser.get("models")
            self.assertEqual(models_cfg["_target_"], "scripts.nga_models.build_fold_models_on_device")
            self.assertIn(sub, models_cfg["models_dir"])
            self.assertEqual(models_cfg["network"], "@network_def")
            self.assertEqual(parser.get("inferer")["_target_"], "scripts.ensemble.FoldEnsemble")
            self.assertEqual(parser.get("display_cutoffs"), cutoffs)
            self.assertIn(sub, parser.get("output_dir"))
            self.assertEqual(parser.get("input_vol_path"), "")

    @unittest.skipUnless(torch.cuda.is_available(), GPU_REQUIRED_MSG)
    def test_network_forward_output_shapes(self):
        """The config's network_def forward on a random (1, 1, 48, 256, 256)
        tensor returns cls logits (1, 2), cls embedding (1, 1024) and seg
        decoder outputs (1, 2, 48, 256, 256)."""
        parser = ConfigParser()
        parser.read_config(os.path.join(BUNDLE_ROOT, "configs", "inference.json"))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        network = parser.get_parsed_content("network_def").to(device)
        network.eval()
        x = torch.rand(VOLUME_SHAPE, device=device)
        with torch.no_grad():
            cls_logits, cls_embedding, seg_maps = network(x)
        self.assertEqual(tuple(cls_logits.shape), (1, 2))
        self.assertEqual(tuple(cls_embedding.shape), (1, 1024))
        self.assertEqual(tuple(seg_maps.shape), (1, 2, 48, 256, 256))

    @unittest.skipUnless(torch.cuda.is_available(), GPU_REQUIRED_MSG)
    def test_build_fold_models_and_fold_ensemble(self):
        """For each checkpoint variant, build_fold_models loads the 5 folds
        (large files) and forward_vol returns 5 per-fold probs, 5 boolean
        votes and, when a class has the majority, yes-voter lower-median sigmoid
        seg probability maps (48, 256, 256) in [0, 1]."""
        variants = [v for v in ("model_250", "model_125") if os.path.isdir(os.path.join(BUNDLE_ROOT, "models", v))]
        self.assertIn("model_250", variants)
        for variant in variants:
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
                    seg = out[name]["ensemble_seg"]
                    self.assertEqual(tuple(seg.shape), (48, 256, 256))
                    self.assertGreaterEqual(float(seg.min()), 0.0)
                    self.assertLessEqual(float(seg.max()), 1.0)
                else:
                    self.assertIsNone(out[name]["ensemble_seg"])
            del fold_models
            torch.cuda.empty_cache()

    def test_fold_ensemble_voting_and_seg_median(self):
        """Deterministic FoldEnsemble contract with stub folds: majority is
        >= 3/5 votes, per-fold decoder logits are sigmoid-transformed and the
        ensemble seg map is the median of the yes-voting folds' maps only,
        and classes without a majority get None."""
        from monai.inferers import Inferer

        models = [_StubFold(0.9 if i < 3 else 0.1, 0.9 if i < 2 else 0.1, fill=i + 1) for i in range(5)]
        ensemble = FoldEnsemble(models)
        self.assertIsInstance(ensemble, Inferer)
        x = torch.rand(VOLUME_SHAPE)
        out = ensemble.forward_vol(x)
        self.assertEqual(ensemble(x)["nga"]["votes"], out["nga"]["votes"])
        self.assertTrue(out["has_positive"])
        self.assertEqual(out["nga"]["votes"], [True, True, True, False, False])
        self.assertEqual(out["lht"]["votes"], [True, True, False, False, False])
        self.assertTrue(out["nga"]["majority_yes"])
        self.assertFalse(out["lht"]["majority_yes"])
        self.assertEqual(len(out["nga"]["cls_probs"]), 5)
        self.assertEqual(tuple(out["nga"]["ensemble_seg"].shape), (48, 256, 256))
        expected = torch.sigmoid(torch.tensor(2.0)).item()
        self.assertAlmostEqual(out["nga"]["ensemble_seg"][0, 0, 0].item(), expected, places=5)
        self.assertIsNone(out["lht"]["ensemble_seg"])

    def test_ensemble_seg_is_a_majority_vote_at_the_cutoff(self):
        """A pixel passes a display cutoff exactly when a strict majority of the
        yes-voting folds passes it, so one dissenting fold cannot veto it."""
        for voters in (3, 4, 5):
            for confident in range(voters + 1):
                # the no-voting folds are confident, and must not count
                fills = [5.0] * confident + [-5.0] * (voters - confident) + [5.0] * (5 - voters)
                models = [_StubFold(0.9 if i < voters else 0.1, 0.1, fill) for i, fill in enumerate(fills)]
                seg = FoldEnsemble(models).forward_vol(torch.rand(VOLUME_SHAPE))["nga"]["ensemble_seg"]
                for cutoff in (0.86, 0.69, 0.85, 0.65):
                    self.assertEqual(bool((seg > cutoff).all()), confident > voters / 2, (voters, confident))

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
