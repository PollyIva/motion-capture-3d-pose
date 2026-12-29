import unittest

import numpy as np

from src.config import load_config
from src.data_builder import project_to_pixels, world_to_camera_virtual
from src.h36m_angles import angles_to_joints3d, expmap_to_rotmat
from src.metrics import corrupt_2d, mpjpe, p_mpjpe
from src.skeleton import (
    COCO17_JOINT_NAMES,
    H36M17_JOINT_NAMES,
    H36M17_LEFT,
    H36M17_RIGHT,
    H36M17_TO_COCO17,
    H36M_32_TO_17,
    H36M_OFFSET_MM,
    H36M_PARENT,
    h36m17_to_coco17,
    h36m32_to_17,
)


class AngleConversionTests(unittest.TestCase):
    def test_zero_expmap_is_identity(self):
        matrices = expmap_to_rotmat(np.zeros((4, 3)))
        self.assertTrue(np.allclose(matrices, np.broadcast_to(np.eye(3), (4, 3, 3))))

    def test_forward_kinematics_shape_and_bones(self):
        joints = angles_to_joints3d(np.zeros((2, 99)))
        self.assertEqual(joints.shape, (2, 32, 3))
        thigh = np.linalg.norm(joints[:, 2] - joints[:, 1], axis=-1)
        self.assertLess(float(thigh.std()), 1e-6)

    def test_bad_shape_raises(self):
        with self.assertRaises(ValueError):
            angles_to_joints3d(np.zeros((5, 33)))


class SkeletonTests(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual(H36M_PARENT.shape, (32,))
        self.assertEqual(H36M_OFFSET_MM.shape, (32, 3))
        self.assertEqual(H36M_32_TO_17.shape, (17,))
        self.assertEqual(len(H36M17_JOINT_NAMES), 17)
        self.assertEqual(len(COCO17_JOINT_NAMES), 17)

    def test_side_pairs(self):
        self.assertEqual(len(H36M17_LEFT), 6)
        self.assertEqual(len(H36M17_RIGHT), 6)
        self.assertFalse(set(H36M17_LEFT) & set(H36M17_RIGHT))

    def test_coco_mapping(self):
        poses = np.arange(17 * 2, dtype=np.float32).reshape(17, 2)
        coco = h36m17_to_coco17(poses)
        self.assertEqual(coco.shape, (17, 2))
        self.assertTrue(np.allclose(coco[[5, 7, 9]], poses[[11, 12, 13]]))
        self.assertTrue(np.allclose(coco[[6, 8, 10]], poses[[14, 15, 16]]))
        self.assertTrue(np.allclose(coco[[11, 13, 15]], poses[[4, 5, 6]]))
        self.assertTrue(np.allclose(coco[[12, 14, 16]], poses[[1, 2, 3]]))
        self.assertEqual(set(H36M17_TO_COCO17.values()), set(range(5, 17)))

    def test_h36m32_to_17(self):
        poses = np.zeros((32, 3), dtype=np.float32)
        poses[H36M_32_TO_17, 0] = 1.0
        reduced = h36m32_to_17(poses)
        self.assertEqual(reduced.shape, (17, 3))
        self.assertTrue(np.all(reduced[:, 0] == 1.0))


class MetricsTests(unittest.TestCase):
    def test_mpjpe_zero(self):
        poses = np.random.default_rng(0).normal(size=(4, 17, 3))
        self.assertAlmostEqual(mpjpe(poses, poses), 0.0, places=6)

    def test_pa_mpjpe_scale_invariant(self):
        poses = np.random.default_rng(1).normal(size=(4, 17, 3))
        self.assertLess(p_mpjpe(2.0 * poses + 0.3, poses), 1e-6)

    def test_corrupt_2d_reproducible(self):
        poses = np.ones((5, 17, 2), dtype=np.float32)
        first = corrupt_2d(poses, 5.0, 0.1, np.random.default_rng(7))
        second = corrupt_2d(poses, 5.0, 0.1, np.random.default_rng(7))
        self.assertTrue(np.array_equal(first, second))
        self.assertEqual(first.shape, poses.shape)


class DataBuilderTests(unittest.TestCase):
    def test_world_to_camera_virtual(self):
        poses = np.array([[[1.0, 2.0, 3.0]]], dtype=np.float32)
        expected = np.array([[[1.0, -2.0, -3.0]]], dtype=np.float32)
        self.assertTrue(np.allclose(world_to_camera_virtual(poses), expected))

    def test_projection(self):
        cfg = load_config()
        camera = cfg["camera"]
        poses = np.zeros((3, 17, 3), dtype=np.float32)
        poses[:, :, 0] = 0.1
        pixels = project_to_pixels(poses, camera)
        self.assertEqual(pixels.shape, (3, 17, 2))
        self.assertTrue(np.allclose(pixels[:, :, 0], camera["principal_point"][0] + 37.5))
        self.assertTrue(np.allclose(pixels[:, :, 1], camera["principal_point"][1]))


if __name__ == "__main__":
    unittest.main()
