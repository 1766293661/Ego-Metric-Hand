"""Measurement geometry, inverse clipping, and fail-closed validity checks."""
import copy
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ego_hand_pipeline.point_rectification import PointFailure, PointRectifier


def camera(K=None, D=None, model='none', size=(640, 480)):
    return {'K': K if K is not None else [[400., 0., 320.], [0., 410., 240.], [0., 0., 1.]],
            'D': D if D is not None else [0.]*4, 'distortion_model': model,
            'resolution': list(size), 'T_camera_reference': np.eye(4).tolist()}


# Exact fixed camera parameters used by the three current recording cameras.
REAL = [
    ('m01', [521.7811108479574, 521.9369960474814, 800.4234319589438, 598.8686518545925],
     [.23141459875848586, -.012406484689848432, -.02543853355284936, .007880556369403687],
     [415.47818962338505, 415.6023161951233, 801.0262609736837, 598.2997302804498]),
    ('m02', [522.0571733899689, 522.2179772090947, 800.85774994031, 598.4672815272748],
     [.23244623600180442, -.015563111303053873, -.02214926621937283, .006750789700967875],
     [415.89538133215274, 416.02348524314914, 802.0801617234582, 597.6976049151752]),
    ('m03', [388.0287404333182, 387.8828721300023, 799.273970382389, 597.3973734302757],
     [.060246934999784785, .013057642052982493, -.003901233710221828, -.0002856581428915969],
     [123.84946583046364, 123.80290816716504, 799.2370438128353, 590.9314965705134]),
]


def matrix(a):
    fx, fy, cx, cy = a
    return np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])


def _check_real_camera_points_match_the_image_map(name, old, D, new):
    K, Kn = matrix(old), matrix(new)
    original = camera(K.tolist(), D, 'equidistant', (1600, 1200))
    target = camera(Kn.tolist(), size=(1600, 1200))
    mx, my = cv2.fisheye.initUndistortRectifyMap(K, np.asarray(D), np.eye(3), Kn,
                                               (1600, 1200), cv2.CV_32FC1)
    valid = (mx >= 0) & (mx < 1599) & (my >= 0) & (my < 1199)
    q = np.array([[x, y] for y in [50., 400., 700., 1100.] for x in [50., 400., 800., 1200., 1500.]])
    norm = (q-Kn[:2, 2])/np.diag(Kn)[:2]
    raw = cv2.fisheye.distortPoints(norm[:, None], K, np.asarray(D)).reshape(-1, 2)
    result = PointRectifier(original, target, valid).convert(raw.reshape(4, 5, 2))
    assert result.valid_mask.all()
    np.testing.assert_allclose(result.points_px.reshape(-1, 2), q, atol=2e-6)
    assert result.roundtrip_error_px.max() < .00001
    np.testing.assert_allclose(raw[:, 0], mx[q[:, 1].astype(int), q[:, 0].astype(int)], atol=.00007)
    np.testing.assert_allclose(raw[:, 1], my[q[:, 1].astype(int), q[:, 0].astype(int)], atol=.00007)
    if name == 'm03':
        # These actual rays exceed OpenCV's distorted-radius pi/2 clamp.
        assert result.fallback_used_mask.any()
    json.dumps(result.stats(), allow_nan=False)


def _check_missing_outside_and_image_support_are_not_filled_or_clipped():
    K = matrix([100., 100., 20., 20.]).tolist()
    cal = camera(K, size=(40, 40));support = np.ones((40, 40), bool)
    support[11, 11] = False
    points = np.array([[10.5, 10.2], [9.1, 9.2], [np.nan, 7.], [8., np.inf],
                       [-.1, 10.], [40., 10.], [39., 20.]])
    result = PointRectifier(cal, cal, support).convert(points)
    assert result.valid_mask.tolist() == [False, True, False, False, False, False, False]
    assert np.isnan(result.points_px[~result.valid_mask]).all()
    np.testing.assert_allclose(result.points_px[1], points[1])
    assert result.failure_flags[0] & PointFailure.INVALID_REMAP_SUPPORT
    assert result.failure_flags[2] & PointFailure.NONFINITE_INPUT
    assert result.failure_flags[4] & PointFailure.RAW_OUT_OF_BOUNDS
    assert result.failure_flags[6] & PointFailure.TARGET_OUT_OF_BOUNDS
    assert np.isnan(points[2, 0])  # The caller's observations were not modified.


def _check_four_target_neighbors_need_valid_raw_bilinear_sampling_without_mask():
    original = camera(matrix([100., 100., 20., 20.]).tolist(), size=(40, 40))
    target = camera(matrix([50., 50., 20., 20.]).tolist(), size=(40, 40))
    result = PointRectifier(original, target).convert(np.array([[38.9, 20.], [20., 20.]]))
    assert result.valid_mask.tolist() == [False, True]
    assert result.failure_flags[0] & PointFailure.INVALID_REMAP_SUPPORT


def _check_same_camera_can_have_different_intrinsics_but_outside_target_is_rejected():
    original = camera();target = camera(matrix([1000., 1000., 320., 240.]).tolist())
    result = PointRectifier(original, target).convert(np.array([[600., 240.], [320., 240.]]))
    assert result.valid_mask.tolist() == [False, True]
    assert result.failure_flags[0] & PointFailure.TARGET_OUT_OF_BOUNDS


def _check_brown_rational_prism_and_tilt_roundtrip(count):
    coefficients = [.06, -.015, .001, -.002, .003, .01, -.002, .0002,
                    .0004, -.0002, .0003, -.0001, .02, -.015][:count]
    original = camera(D=coefficients, model='opencv')
    target = camera(matrix([380., 390., 320., 240.]).tolist())
    norm = np.array([[x, y] for y in [-.35, 0., .35] for x in [-.45, 0., .45]])
    source = cv2.projectPoints(np.c_[norm, np.ones(len(norm))], np.zeros(3), np.zeros(3),
                               np.asarray(original['K']), np.asarray(coefficients))[0].reshape(-1, 2)
    result = PointRectifier(original, target).convert(source)
    assert result.valid_mask.all()
    np.testing.assert_allclose(result.points_px, norm*np.diag(target['K'])[:2]+np.asarray(target['K'])[:2, 2], atol=1e-7)
    assert result.roundtrip_error_px.max() < 1e-7


def _check_fisheye_monotonic_front_hemisphere_and_opencv_failure_fallback():
    K = matrix([100., 100., 400., 400.]).tolist()
    raw = camera(K, [0.]*4, 'equidistant', (800, 800));target = camera(K, size=(800, 800))
    rectifier = PointRectifier(raw, target)
    result = rectifier.convert(np.array([[650., 400.], [420., 400.]]))
    assert not result.valid_mask[0]
    assert result.failure_flags[0] & PointFailure.NOT_FRONT_FACING
    with patch.object(cv2.fisheye, 'undistortPoints', side_effect=lambda pixels, *a, **kw: np.zeros_like(pixels)):
        rescued = rectifier.convert(np.array([[420., 400.]]))
    assert rescued.valid_mask[0] and rescued.fallback_used_mask[0]
    np.testing.assert_allclose(rescued.points_px[0], [400+100*np.tan(.2), 400], atol=1e-8)
    folded = PointRectifier(camera(K, [-.5, 0., 0., 0.], 'equidistant', (800, 800)), target)
    assert folded.convert(np.array([[460., 400.]])).failure_flags[0] & PointFailure.INVERSE_DOMAIN


def _check_brown_failed_inverse_roundtrip_is_rejected():
    with patch.object(cv2, 'undistortPointsIter', side_effect=lambda pixels, *a: np.zeros_like(pixels)):
        result = PointRectifier(camera(D=[.1, 0., 0., 0.], model='brown'), camera()).convert([[350., 250.]])
    assert not result.valid_mask[0]
    assert result.failure_flags[0] & PointFailure.ROUNDTRIP_FAILED
    assert np.isnan(result.points_px).all()


def _check_virtual_rotation_changed_extrinsics_and_unsupported_geometry_are_rejected(change):
    original = camera();target = copy.deepcopy(original)
    if change == 'extrinsics':target['T_camera_reference'][0][3] = .01
    if change == 'rotation':target['Q'] = [[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]
    if change == 'nested_rotation':target['rectification'] = {'R_rectification': [[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]}
    if change == 'skew':target['K'][0][1] = .1
    if change == 'target_distortion':target['D'][0] = .1
    with unittest.TestCase().assertRaises(ValueError):PointRectifier(original, target)


def _check_shapes_metadata_and_validation():
    rectifier = PointRectifier(camera(), camera())
    assert rectifier.convert(np.empty((0, 21, 2))).points_px.shape == (0, 21, 2)
    one = rectifier.convert(np.array([320., 240.]))
    assert one.valid_mask.shape == () and bool(one.valid_mask)
    json.dumps(rectifier.metadata, allow_nan=False);json.dumps(one.stats(), allow_nan=False)
    with unittest.TestCase().assertRaises(ValueError):rectifier.convert(np.zeros((3, 3)))
    with unittest.TestCase().assertRaises(ValueError):PointRectifier(camera(), camera(), valid_mask=np.ones((4, 4)))
    with unittest.TestCase().assertRaises(ValueError):PointRectifier(camera(), camera(), roundtrip_tolerance_px=0)
    with unittest.TestCase().assertRaises(ValueError):PointRectifier(camera(D=[1., 2.], model='equidistant'), camera())


class PointRectificationTests(unittest.TestCase):
    def test_real_calibrations(self):
        for values in REAL:
            with self.subTest(camera=values[0]):_check_real_camera_points_match_the_image_map(*values)

    def test_brown_coefficient_variants(self):
        for count in (4, 5, 8, 12, 14):
            with self.subTest(coefficients=count):_check_brown_rational_prism_and_tilt_roundtrip(count)

    def test_rejected_geometry(self):
        for change in ('extrinsics', 'rotation', 'nested_rotation', 'skew', 'target_distortion'):
            with self.subTest(change=change):_check_virtual_rotation_changed_extrinsics_and_unsupported_geometry_are_rejected(change)

    def test_missing_observations(self):_check_missing_outside_and_image_support_are_not_filled_or_clipped()
    def test_forward_sampling_support(self):_check_four_target_neighbors_need_valid_raw_bilinear_sampling_without_mask()
    def test_target_domain(self):_check_same_camera_can_have_different_intrinsics_but_outside_target_is_rejected()
    def test_fisheye_domain_and_inverse_fallback(self):_check_fisheye_monotonic_front_hemisphere_and_opencv_failure_fallback()
    def test_failed_brown_roundtrip(self):_check_brown_failed_inverse_roundtrip_is_rejected()
    def test_api_shapes(self):_check_shapes_metadata_and_validation()


if __name__ == '__main__':
    unittest.main()
