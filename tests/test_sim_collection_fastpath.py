"""Collection optimizations preserve maps without requiring compiled raycasters."""

import ast
from pathlib import Path
import unittest
from unittest import mock

import numpy as np
import scipy
from scipy.ndimage import binary_dilation, convolve, generate_binary_structure, label
try:
    from shapely.geometry import MultiPolygon, Point, Polygon
except ImportError:
    MultiPolygon = Point = Polygon = None


SOURCE = Path(__file__).resolve().parents[1] / 'scripts/sim_utils.py'


def load_simulator_classes():
    source = ast.parse(SOURCE.read_text(encoding='utf-8'))
    source.body = [node for node in source.body
                   if isinstance(node, ast.ClassDef) and node.name in ('Mapper', 'FrontierPlanner')]
    make_map = mock.Mock(side_effect=lambda array: array)
    namespace = {'np': np, 'scipy': scipy, 'binary_dilation': binary_dilation,
                 'convolve': convolve, 'generate_binary_structure': generate_binary_structure,
                 'label': label,
                 'makePyOMap': make_map}
    exec(compile(source, str(SOURCE), 'exec'), namespace)
    return namespace, make_map


class CollectionFastpathTests(unittest.TestCase):
    def setUp(self):
        self.namespace, self.make_map = load_simulator_classes()
        self.Mapper = self.namespace['Mapper']
        self.config = {'dilate_diam_for_planning': 1, 'laser_range_m': 2,
                       'pixel_per_meter': 1, 'num_laser': 10}

    def test_nearest_costs_are_distances_without_creating_raycasters(self):
        planner = self.namespace['FrontierPlanner'](score_mode='nearest')
        frontiers = np.array([[1, 2], [4, 6], [7, 10]])
        result = planner.score_frontiers(frontiers, np.array([1, 2]), [], None, {},
                                         obs_map=np.full((8, 12), 0.5))
        np.testing.assert_array_equal(result[0], frontiers)
        np.testing.assert_allclose(result[1], [0, 5, 10])
        self.assertEqual(result[2:], (None, None, None, None))
        self.make_map.assert_not_called()

    def test_lightweight_observations_match_normal_mapper_including_reobserved_walls(self):
        gt = np.zeros((9, 9))
        gt[3, 3] = 1
        normal = self.Mapper(gt, self.config)
        light = self.Mapper(gt, self.config, lightweight=True)
        scans = [
            {'vis_ind': np.array([[2, 2], [3, 3], [4, 4]]),
             'actual_hit_points': np.array([[3, 3]])},
            # A previously occupied cell remains occupied even if subsequently
            # included among the visible free cells by the flood-fill boundary.
            {'vis_ind': np.array([[3, 3], [4, 4], [5, 5]]),
             'actual_hit_points': np.empty((0, 2), dtype=int)},
        ]
        for mapper in (normal, light):
            mapper.get_instant_obs_at_pose = mock.Mock(side_effect=scans)
            mapper.observe_and_accumulate_given_pose([2, 2])
            mapper.observe_and_accumulate_given_pose([4, 4])
        np.testing.assert_array_equal(light.obs_map, normal.obs_map)
        self.assertEqual(light.obs_map[3, 3], 1)
        self.assertEqual(light.obs_map[5, 5], 0)
        self.assertEqual(light.obs_map[0, 0], 0.5)
        self.assertEqual(len(normal.accum_hit_points), 1)
        self.assertEqual(len(light.accum_hit_points), 0)
        for name in ('prev_obs_map', 'prev_pred_map', 'curr_pred_map',
                     'combined_pred_map', 'combined_obs1_pred2_map', 'combined_obs_map'):
            self.assertIsNone(getattr(light, name))
            self.assertIsInstance(getattr(normal, name), np.ndarray)

    def test_unknown_as_occupied_reaches_inflate_map_and_preserves_free_frontier_goals(self):
        for use_distance_transform in (False, True):
            with self.subTest(use_distance_transform=use_distance_transform):
                mapper = self.Mapper(np.zeros((7, 7)), self.config,
                                     use_distance_transform_for_planning=use_distance_transform,
                                     lightweight=True)
                mapper.obs_map[:] = 0
                mapper.obs_map[3, 3] = 0.5
                mapper.obs_map[1, 1] = 1
                allow_unknown = mapper.get_inflated_planning_maps(unknown_as_occ=False)
                block_unknown = mapper.get_inflated_planning_maps(unknown_as_occ=True)
                self.assertTrue(np.isfinite(allow_unknown[3, 3]))
                self.assertTrue(np.isinf(block_unknown[3, 3]))
                self.assertTrue(np.isinf(allow_unknown[1, 1]))
                self.assertTrue(np.isinf(block_unknown[1, 1]))
                # Frontier detection returns observed free cells beside unknown,
                # not the unknown cells themselves, so those goals stay usable.
                self.assertTrue(np.isfinite(block_unknown[3, 2]))
                self.assertTrue(np.isfinite(block_unknown[2, 3]))
                self.assertGreaterEqual(float(block_unknown[3, 2]), 1)

    def test_detected_frontier_goals_are_observed_free_and_plannable(self):
        mapper = self.Mapper(np.zeros((20, 20)), self.config, lightweight=True)
        mapper.obs_map[:, :10] = 0
        planner = self.namespace['FrontierPlanner'](score_mode='nearest')
        centers, frontier_mask, count = planner.get_frontier_centers_given_obs_map(mapper.obs_map)
        self.assertGreater(count, 0)
        costs = mapper.get_inflated_planning_maps(unknown_as_occ=True)
        for row, col in centers:
            self.assertEqual(mapper.obs_map[row, col], 0)
            self.assertTrue(frontier_mask[row, col])
            self.assertTrue(np.isfinite(costs[row, col]))


@unittest.skipIf(Polygon is None, 'Shapely is required for simulator geometry tests')
class VisibilityGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = SOURCE.with_name('simple_mask_utils.py')
        tree = ast.parse(path.read_text(encoding='utf-8'))
        tree.body = [node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name == 'select_visibility_polygon']
        namespace = {'MultiPolygon': MultiPolygon, 'Point': Point, 'Polygon': Polygon}
        exec(compile(tree, str(path), 'exec'), namespace)
        cls.select_polygon = staticmethod(namespace['select_visibility_polygon'])

    def test_multipart_visibility_uses_component_containing_robot(self):
        left = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)])
        right = Polygon([(10, 0), (16, 0), (16, 6), (10, 6)])
        selected = self.select_polygon(MultiPolygon([left, right]), [2, 2])
        self.assertTrue(selected.equals(left))
        # Covers includes a robot exactly on the buffered component boundary.
        self.assertTrue(self.select_polygon(MultiPolygon([left, right]), [0, 2]).equals(left))

    def test_multipart_without_robot_and_empty_boundary_fail_explicitly(self):
        left = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)])
        right = Polygon([(10, 0), (16, 0), (16, 6), (10, 6)])
        with self.assertRaisesRegex(ValueError, 'contains the robot'):
            self.select_polygon(MultiPolygon([left, right]), [7, 2])
        with self.assertRaisesRegex(ValueError, 'empty or degenerate'):
            self.select_polygon(Polygon(), [2, 2])


if __name__ == '__main__':
    unittest.main()
