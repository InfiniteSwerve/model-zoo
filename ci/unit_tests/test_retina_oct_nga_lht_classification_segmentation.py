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
FoldEnsemble's voting and yes-voter-averaging logic is additionally pinned
deterministically with stub models.

CPU-only tests cover the checkpoint contract (the remapped fold state dict
must match the bundle model exactly, with the fitted segmentation head), the
local weight-presence check, raw-map clipping in the output writer, the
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

import numpy as np  # noqa: E402
import tifffile  # noqa: E402
import torch  # noqa: E402  (must follow the CUBLAS_WORKSPACE_CONFIG default)
from monai.bundle import ConfigParser  # noqa: E402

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
# torch.rand(VOLUME_SHAPE)), recorded on GPU from the verified pre-PR state.
# Compared against float decoder outputs with atol 1e-3 -- deliberately NOT
# against the uint8 TIFF, whose 1/255 rounding would hide sub-0.004 score drift.
GOLDEN_FOLD_LOGITS = {
    "model_250": [
        {
            "cls": [-1.732248, -3.690682],
            "nga": [
                -0.01681,
                -0.030701,
                -0.031434,
                -0.015254,
                -0.023755,
                -0.006601,
                -0.006686,
                -0.009483,
                -0.030096,
                -0.013876,
                -0.013367,
                0.001971,
                -0.01675,
                -0.011418,
                0.017614,
                -0.032642,
            ],
            "lht": [
                -0.023875,
                -0.023223,
                0.002449,
                0.032599,
                0.038751,
                -0.001301,
                -0.002662,
                0.044036,
                0.007301,
                0.004127,
                -0.049845,
                -0.010117,
                0.021647,
                0.007992,
                0.045645,
                -0.020902,
            ],
        },
        {
            "cls": [-2.584215, -3.736985],
            "nga": [
                -0.012409,
                -0.021297,
                -0.017992,
                -0.007712,
                -0.016444,
                -0.011994,
                -0.00918,
                -0.004435,
                -0.020081,
                -0.004307,
                -0.019718,
                -0.006613,
                -0.001558,
                0.002262,
                0.024158,
                -0.026674,
            ],
            "lht": [
                -0.02695,
                -0.018767,
                0.00048,
                0.030279,
                0.044797,
                0.008889,
                -0.009422,
                0.039692,
                0.013156,
                0.004018,
                -0.042307,
                -0.008153,
                0.027087,
                0.011111,
                0.049392,
                0.001215,
            ],
        },
        {
            "cls": [-1.434404, -3.644355],
            "nga": [
                -0.010135,
                -0.011839,
                -0.013112,
                -0.006893,
                -0.013435,
                0.003264,
                0.009874,
                -0.0049,
                -0.024511,
                -0.006067,
                -0.000981,
                0.012752,
                -0.001664,
                -0.005516,
                0.016678,
                -0.023498,
            ],
            "lht": [
                -0.028301,
                -0.021159,
                -0.001522,
                0.03556,
                0.03935,
                -0.001729,
                -0.002924,
                0.044815,
                0.007838,
                0.013301,
                -0.051303,
                -0.007436,
                0.020781,
                0.009366,
                0.051647,
                -0.019126,
            ],
        },
        {
            "cls": [-3.246752, -5.229564],
            "nga": [
                -0.02339,
                -0.030938,
                -0.02682,
                -0.021728,
                -0.03128,
                -0.007517,
                -0.017983,
                -0.01893,
                -0.03324,
                -0.019522,
                -0.01703,
                -0.013062,
                -0.018942,
                -0.014582,
                0.015023,
                -0.033271,
            ],
            "lht": [
                -0.024663,
                -0.023762,
                -0.001645,
                0.03331,
                0.03381,
                -0.016703,
                -0.012012,
                0.047971,
                0.011736,
                0.007516,
                -0.063555,
                -0.007014,
                0.02743,
                0.014083,
                0.038448,
                -0.013601,
            ],
        },
        {
            "cls": [-2.353189, -4.560455],
            "nga": [
                -0.010976,
                -0.013565,
                -0.01911,
                -0.004764,
                -0.009407,
                0.007452,
                0.002324,
                0.010156,
                -0.016246,
                0.000432,
                0.00768,
                0.009831,
                -0.007617,
                -0.003668,
                0.026653,
                -0.018042,
            ],
            "lht": [
                -0.024043,
                -0.008893,
                0.004861,
                0.037326,
                0.036283,
                -0.012264,
                0.01436,
                0.045217,
                0.010948,
                0.00908,
                -0.056972,
                0.009439,
                0.038152,
                0.019942,
                0.050589,
                -0.03021,
            ],
        },
    ],
    "model_125": [
        {
            "cls": [-8.282022, -3.814247],
            "nga": [
                0.011918,
                0.002531,
                0.015703,
                0.019666,
                0.010492,
                0.016511,
                0.01779,
                0.010714,
                -0.003065,
                0.001415,
                0.0118,
                0.027672,
                0.017075,
                0.030943,
                0.007528,
                -0.003573,
            ],
            "lht": [
                0.014333,
                0.01766,
                0.046133,
                0.076379,
                0.070506,
                0.024112,
                0.050933,
                0.09346,
                0.050743,
                0.044447,
                -0.022726,
                0.041829,
                0.07211,
                0.058929,
                0.076326,
                0.013815,
            ],
        },
        {
            "cls": [-8.828267, -4.100088],
            "nga": [
                -0.014122,
                -0.021756,
                -0.012183,
                0.0077,
                -0.002759,
                -0.010636,
                -0.000192,
                0.002991,
                -0.00716,
                0.005231,
                -0.010359,
                0.003653,
                0.004719,
                0.018694,
                0.008362,
                -0.023228,
            ],
            "lht": [
                -0.004668,
                0.020461,
                0.031563,
                0.056684,
                0.067471,
                0.029998,
                0.034812,
                0.079957,
                0.044764,
                0.040132,
                -0.00987,
                0.035629,
                0.067366,
                0.046849,
                0.088135,
                0.039629,
            ],
        },
        {
            "cls": [-9.018102, -5.139309],
            "nga": [
                -0.004135,
                -0.011677,
                -0.008142,
                0.003668,
                -0.0002,
                0.007704,
                0.019534,
                0.007543,
                -0.009351,
                -0.006545,
                0.009333,
                0.023795,
                0.011101,
                0.021299,
                0.006348,
                -0.011117,
            ],
            "lht": [
                0.014144,
                0.008629,
                0.018264,
                0.053011,
                0.070207,
                0.037655,
                0.029002,
                0.082375,
                0.040788,
                0.039207,
                -0.012435,
                0.033464,
                0.060964,
                0.050165,
                0.094234,
                0.021305,
            ],
        },
        {
            "cls": [-8.925257, -5.997669],
            "nga": [
                0.004133,
                -0.016262,
                -0.00337,
                -0.001191,
                -0.011685,
                1.1e-05,
                0.001469,
                0.008447,
                -0.019941,
                -0.013012,
                -0.010344,
                0.006912,
                -0.003669,
                0.018097,
                0.00726,
                -0.019419,
            ],
            "lht": [
                0.017624,
                -0.002746,
                0.004824,
                0.047703,
                0.052084,
                0.000849,
                0.027595,
                0.055901,
                0.01947,
                0.016978,
                -0.046704,
                0.031704,
                0.053623,
                0.046561,
                0.065083,
                -0.002455,
            ],
        },
        {
            "cls": [-10.253489, -5.734316],
            "nga": [
                0.005928,
                -0.009033,
                -0.00823,
                0.009037,
                -0.001784,
                0.009917,
                0.010689,
                0.00228,
                -0.019903,
                -0.004043,
                0.008123,
                0.021621,
                0.006933,
                0.014895,
                0.00951,
                -0.005595,
            ],
            "lht": [
                0.005982,
                0.028975,
                0.03927,
                0.074754,
                0.076813,
                0.032893,
                0.053393,
                0.114972,
                0.051843,
                0.053684,
                -0.016859,
                0.051235,
                0.082572,
                0.059313,
                0.100939,
                0.016259,
            ],
        },
    ],
}


class _StubFold(torch.nn.Module):
    """Minimal stand-in for one fold model with fixed class logits and seg
    decoder outputs filled with a per-fold constant, so FoldEnsemble's voting
    and yes-voter averaging can be checked deterministically."""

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
        its decoder head is the fitted one (non-zero bias; the training-time
        head had exactly zero bias)."""
        ckpt = torch.load(MODEL250_FOLD0, map_location="cpu", weights_only=True)
        state = remap_flash_to_nonflash(ckpt)
        model = nga_models.build_model()
        self.assertEqual(set(state.keys()), set(model.state_dict().keys()))
        model.load_state_dict(state, strict=True)
        bias = model.state_dict()["decoder.head.bias"]
        self.assertGreater(float(bias.abs().max()), 0.01)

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
        seg[0, hits, 100:120, 100:116] = 200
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

    def test_save_outputs_clips_raw_maps(self):
        """run_inference_and_save treats decoder outputs as raw 0-1 scores:
        it clips to [0, 1] (no sigmoid), writes an all-zero map when a class
        has no majority, and prints the config-provided display cutoffs."""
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
                run_inference_and_save(ensemble_out, tmp, "vol.vol", {"nga": 0.219, "lht": 0.209})
            self.assertIn("0.219", buf.getvalue())
            self.assertIn("0.209", buf.getvalue())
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
            (["inference.json"], "model_250", "nga_preprocess.preprocess_vol", {"nga": 0.222, "lht": 0.217}),
            (
                ["inference.json", "model_125.json"],
                "model_125",
                "nga_preprocess.preprocess_vol_trilinear",
                {"nga": 0.219, "lht": 0.209},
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
        votes and, when a class has the majority, yes-voter-averaged seg
        decoder outputs (48, 256, 256)."""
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
                    self.assertEqual(tuple(out[name]["ensemble_seg"].shape), (48, 256, 256))
                else:
                    self.assertIsNone(out[name]["ensemble_seg"])
            del fold_models
            torch.cuda.empty_cache()

    def test_fold_ensemble_voting_and_averaging(self):
        """Deterministic FoldEnsemble contract with stub folds: majority is
        >= 3/5 votes, ensemble seg decoder outputs average the yes-voting folds
        only, and classes without a majority get None."""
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
