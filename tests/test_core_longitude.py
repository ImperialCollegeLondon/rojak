import numpy as np
import pytest

from rojak.core.longitude import is_periodic_longitude, wrap_longitude, wrap_longitude_offset


class TestWrapLongitude:
    @pytest.mark.parametrize(
        ("start", "lons", "expected"),
        [
            pytest.param(-180.0, [180.0, 190.0, 359.5, 360.0], [-180.0, -170.0, -0.5, 0.0], id="0_360_to_-180_180"),
            pytest.param(0.0, [-180.0, -0.5, 0.0, 179.5], [180.0, 359.5, 0.0, 179.5], id="-180_180_to_0_360"),
            pytest.param(
                -10.0, [-10.0, -10.5, 349.5, 350.0], [-10.0, 349.5, 349.5, -10.0], id="window_from_grid_start"
            ),
            pytest.param(0.0, [720.0, -720.0, 1000.0], [0.0, 0.0, 280.0], id="many_turns"),
        ],
    )
    def test_wrapped_values(self, start: float, lons: list[float], expected: list[float]) -> None:
        np.testing.assert_allclose(wrap_longitude(np.array(lons), start), expected)

    @pytest.mark.parametrize("start", [-180.0, -10.0, 0.0, 175.0])
    def test_output_in_window_and_same_place_on_globe(self, start: float) -> None:
        lons = np.linspace(-1000, 1000, 2001)
        wrapped = wrap_longitude(lons, start)
        assert (wrapped >= start).all()
        assert (wrapped < start + 360).all()
        # Each longitude moves by a whole number of turns, so it stays at the same place
        turns = (wrapped - lons) / 360
        np.testing.assert_allclose(turns, np.round(turns), atol=1e-9)


class TestWrapLongitudeOffset:
    @pytest.mark.parametrize(
        ("offset", "expected"),
        [
            (0.0, 0.0),
            (179.5, 179.5),
            (180.0, -180.0),
            (-180.0, -180.0),
            (-190.0, 170.0),
            (350.0, -10.0),
            (-350.0, 10.0),
            (720.0, 0.0),
        ],
    )
    def test_wrapped_values_relative_to_zero(self, offset: float, expected: float) -> None:
        np.testing.assert_allclose(wrap_longitude_offset(np.array([offset]), 0.0), [expected])

    @pytest.mark.parametrize(
        ("lons", "relative_to", "expected"),
        [
            pytest.param([170.0, 179.5, -180.0, -175.0], 175.0, [-5.0, 4.5, 5.0, 10.0], id="across_antimeridian"),
            pytest.param([175.0, -175.0], -178.0, [-7.0, 3.0], id="across_antimeridian_negative_reference"),
            pytest.param([355.0, 0.0, 5.0], 2.0, [-7.0, -2.0, 3.0], id="across_0_360_seam"),
            pytest.param([358.0, 0.0, 2.0], 0.0, [-2.0, 0.0, 2.0], id="reference_on_0_360_seam"),
            pytest.param([170.0, 190.0], -175.0, [-15.0, 5.0], id="lons_0_to_360_negative_reference"),
            pytest.param([-10.0, 10.0], 355.0, [-5.0, 15.0], id="lons_-180_to_180_reference_above_180"),
        ],
    )
    def test_wrapped_values(self, lons: list[float], relative_to: float, expected: list[float]) -> None:
        np.testing.assert_allclose(wrap_longitude_offset(np.array(lons), relative_to), expected)

    @pytest.mark.parametrize("relative_to", [0.0, 175.0, -178.0, 359.0])
    def test_output_in_range(self, relative_to: float) -> None:
        half_circle: float = 180
        wrapped = wrap_longitude_offset(np.linspace(-1000, 1000, 2001), relative_to)
        assert (wrapped >= -half_circle).all()
        assert (wrapped < half_circle).all()

    @pytest.mark.parametrize("relative_to", [0.0, 175.0, -178.0, 359.0])
    def test_independent_of_longitude_convention(self, relative_to: float) -> None:
        lons_180 = np.arange(-180, 180, 0.5)
        lons_360 = np.where(lons_180 < 0, lons_180 + 360, lons_180)
        np.testing.assert_allclose(
            wrap_longitude_offset(lons_180, relative_to), wrap_longitude_offset(lons_360, relative_to)
        )


class TestIsPeriodicLongitude:
    @pytest.mark.parametrize(
        ("lons", "expected"),
        [
            pytest.param(np.arange(0.0, 360.0, 0.25), True, id="global_0_360"),
            pytest.param(np.arange(-180.0, 180.0, 0.25), True, id="global_minus180_180"),
            pytest.param(np.arange(-80.0, 20.1, 0.25), False, id="regional"),
            pytest.param(np.arange(0.0, 360.1, 0.25), False, id="seam_covered_by_both_0_and_360"),
            pytest.param(np.linspace(0.0, 360.0, 361), False, id="seam_covered_inclusive_linspace"),
            pytest.param(np.arange(0.0, 270.0, 1.0), False, id="sector_of_90_degrees_missing"),
            pytest.param(np.array([0.0, 0.5, *np.arange(1.0, 360.0, 1.0)]), True, id="irregular_spacing_global"),
            pytest.param(np.array([0.0, 180.0]), True, id="two_points_gap_equals_spacing"),
            pytest.param(np.array([10.0]), False, id="single_longitude"),
            pytest.param(np.arange(359.75, -0.1, -0.25), True, id="global_descending"),
            pytest.param(
                np.setdiff1d(np.arange(0.0, 360.0, 1.0), np.arange(100.0, 150.0, 1.0)),
                True,
                id="global_with_hole_away_from_seam",
            ),
            pytest.param(np.arange(0.0, 350.0, 1.0), False, id="nearly_global"),
            pytest.param(np.linspace(0, 360, 1441)[:-1], True, id="global_linspace"),
        ],
    )
    def test_classifies_longitudes(self, lons: np.ndarray, expected: bool) -> None:
        assert is_periodic_longitude(lons) is expected

    def test_order_of_longitudes_does_not_matter(self) -> None:
        lons = np.arange(-180.0, 180.0, 0.25)
        shuffled = np.random.default_rng(42).permutation(lons)
        assert is_periodic_longitude(shuffled) is True
