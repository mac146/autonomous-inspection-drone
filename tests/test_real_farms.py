import math

from simulation import real_farm_report as r
from simulation import real_farms as f


def test_positions_are_metres_with_north_and_west_positive():
    for key, farm in f.FARMS.items():
        points = f.turbines_m(key)
        assert len(points) == len(farm["turbines"])
        assert all(100 < gap < 2000 for gap in f.spacing_m(points))
        _, lat, lon = max(farm["turbines"], key=lambda t: t[1])
        north = max(points, key=lambda p: p[1])
        assert math.isclose(north[1] - points[0][1], (lat - farm["turbines"][0][1]) * f.M_PER_DEG)
        assert (north[2] > 0) == (lon < farm["turbines"][0][2]) or north == points[0]


def test_wind_between_the_two_heights_matches_both_ends():
    hour = {"wind_speed_10m": 4.0, "wind_speed_100m": 8.0}
    assert math.isclose(f.speed_at(hour, 10), 4) and math.isclose(f.speed_at(hour, 100), 8)
    assert 4 < f.speed_at(hour, 64) < 8


def test_site_keeps_real_spacing_and_the_same_seed_gives_the_same_site():
    site = f.to_site("middelgrunden", count=6, seed=2)
    assert len(site.turbines) == 6 and site == f.to_site("middelgrunden", count=6, seed=2)
    a, b = site.turbines[:2]
    assert 150 < math.hypot(a.x - b.x, a.y - b.y) < 250
    assert all(site.fence_x[0] < t.x < site.fence_x[1] for t in site.turbines)


def test_headwind_slows_a_leg_and_the_drone_never_exceeds_its_airspeed():
    d = r.DRONES["ours"]
    still = r.leg_s(d, (0, 0), (100, 0), (0, 0))
    assert math.isclose(still, 100 / d.cruise)
    assert math.isclose(r.leg_s(d, (0, 0), (100, 0), (-5, 0)), 100 / (d.max_airspeed - 5))


def test_trip_fits_the_battery_and_one_more_turbine_does_not():
    d, line = r.DRONES["ours"], [(str(i), 200.0 * i, 0.0) for i in range(10)]
    n, left = r.best_trip(d, line, 100.0, 50.0)
    assert 1 < n < 10 and left >= 0
    assert all(r.spare_s(d, f.nearest_order(line, s)[:n + 1], 100.0, 50.0) < 0 for s in range(10))


def test_direction_rule_on_every_side_only_passes_in_light_wind():
    assert r.worst_side_share(1.5, 1.4) == 1
    assert 0 < r.worst_side_share(1.5, 1.8) < 1
    assert r.worst_side_share(1.5, 2.2) == 0
