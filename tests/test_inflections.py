import unittest

from vcsel_analyzer.core.inflections import edge_inflections


class InflectionTests(unittest.TestCase):
    def test_single_negative_width(self):
        row, = edge_inflections([5, 2, -3, 4], [8, 0])
        self.assertAlmostEqual(row['inflection_nm'], 4)

    def test_overlapping_out_of_order(self):
        first, second = edge_inflections([0, 1, 1, 2, 1, 1, 0], [-4, 4])
        self.assertEqual(first['parameter'], 'k7')
        self.assertAlmostEqual(first['inflection_nm'], 0.0424959759227313, 13)
        self.assertAlmostEqual(second['shift_nm'], -first['shift_nm'], 13)

    def test_merged_and_cancelled(self):
        for params in ([0, 1, 1, 0, 1, 1, .5], [0, 1, 1, 0, -1, 1, 0]):
            for row in edge_inflections(params, [-4, 4]):
                self.assertIsNone(row['inflection_nm'])

    def test_opposite_steps_and_clipped_range(self):
        p = [0, 1, 1, 0, -1, 1, 1]
        self.assertLess(edge_inflections(p, [-2, 3])[0]['shift_nm'], 0)
        self.assertIsNone(edge_inflections(p, [-.01, 3])[0]['shift_nm'])
