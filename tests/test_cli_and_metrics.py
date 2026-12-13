"""Unit tests for Forge3D CLI parsing, profile mapping, benchmarks, and Honest QA metrics."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import forge3d  # noqa: E402
from honest_qa_metrics import (  # noqa: E402
    cluster_3d_outlier_points,
    compute_closeup_feature_retention,
    compute_foreground_ssim,
    compute_honest_score,
    compute_silhouette_metrics,
)


class TestForge3DCLIAndBudgets(unittest.TestCase):
    def test_cli_parser_defaults_and_flags(self) -> None:
        parser = forge3d.build_parser()
        args = parser.parse_args(["model.glb", "--tris", "2000", "--profile", "hero", "--no-delight", "--sharp-angle", "45"])
        self.assertEqual(args.input_model, "model.glb")
        self.assertEqual(args.tris, 2000)
        self.assertEqual(args.profile, "hero")
        self.assertTrue(args.no_delight)
        self.assertAlmostEqual(args.sharp_angle, 45.0)

    def test_list_profiles_command(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = forge3d.main(["--list-profiles"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        for prof in forge3d.ALL_PROFILES:
            self.assertIn(prof, out)

    def test_all_profiles_resolve_cleanly(self) -> None:
        for prof in forge3d.ALL_PROFILES:
            atype, bprof, cfg = forge3d.resolve_profile_and_type(prof, forge3d.BUDGETS_PATH)
            self.assertEqual(atype, prof)
            self.assertIn("lod0_max_tris", cfg)
            self.assertGreater(cfg["lod0_max_tris"], cfg["lod1_max_tris"])
            self.assertGreater(cfg["lod1_max_tris"], cfg["lod2_max_tris"])
            self.assertTrue(bprof)

    def test_phase3_benchmarks_integrity(self) -> None:
        bench_path = ROOT / "docs" / "examples" / "phase3_benchmarks.json"
        data = json.loads(bench_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(data), 5)
        cats = {row["category"] for row in data}
        self.assertTrue({"humanoid", "animal", "vehicle", "prop", "weapon"}.issubset(cats))
        for row in data:
            self.assertEqual(row["verdict"], "PASSED")
            self.assertEqual(row["lost_3d_regions"], 0)
            self.assertGreater(row["source_tris"], row["lod0_tris"])
            self.assertGreater(row["elapsed_sec"], 0.0)


class TestHonestQAMetrics(unittest.TestCase):
    def test_silhouette_ssim_and_feature_loss(self) -> None:
        yy, xx = np.mgrid[0:128, 0:128]
        mask = ((xx - 64) ** 2 + (yy - 64) ** 2) <= 40 ** 2
        alpha = mask.astype(np.float32)
        src = np.full((128, 128, 3), 0.14, dtype=np.float32)
        src[mask] = [0.75, 0.55, 0.42]
        src[50:58, 46:54] = [0.05, 0.05, 0.05]
        src[50:58, 74:82] = [0.05, 0.05, 0.05]
        src[78:86, 54:74] = [0.16, 0.04, 0.04]

        sil = compute_silhouette_metrics(alpha, alpha)
        ssim = compute_foreground_ssim(src, src, mask, mask)
        self.assertEqual(sil["iou"], 1.0)
        self.assertEqual(ssim["ssim_rgb"], 1.0)

        blank = np.full((128, 128, 3), 0.14, dtype=np.float32)
        blank[mask] = [0.75, 0.55, 0.42]
        feat_lost = compute_closeup_feature_retention(src, blank, mask, mask)
        self.assertTrue(feat_lost["has_salient_features"])
        self.assertLess(feat_lost["feature_recall"], 0.35)

    def test_3d_outlier_clustering_and_honest_score(self) -> None:
        pts = np.zeros((200, 3), dtype=np.float64)
        pts[:, 0] = np.linspace(-0.5, 0.5, 200)
        dists = np.zeros(200, dtype=np.float64)
        dists[170:190] = 0.08  # coherent protruding cluster (> 2.5% diag)
        clusters = cluster_3d_outlier_points(
            pts, dists, np.array([-0.5, -0.5, 0.0]), np.array([0.5, 0.5, 1.0]), diag=1.732
        )
        self.assertGreaterEqual(len(clusters), 1)

        score_fail = compute_honest_score(
            {
                "mean_iou": 0.90,
                "mean_ssim": 0.80,
                "mean_perceptual_dist": 0.14,
                "closeup_feature_recall": 0.70,
                "p95_src_to_out_ratio": 0.015,
                "lost_3d_cluster_count": 1,
                "missing_sil_blob_count": 0,
                "tech_fraction": 1.0,
            },
            ["small_feature_retention"],
        )
        self.assertLess(score_fail, 75.0)


if __name__ == "__main__":
    unittest.main()
