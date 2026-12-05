# test zonal stats
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
import simplejson
from affine import Affine
from shapely.geometry import Point, Polygon

from rasterstats import raster_stats, zonal_stats
from rasterstats.io import read_featurecollection, read_features
from rasterstats.utils import VALID_STATS

data_dir = Path(__file__).parent / "data"
raster = data_dir / "slope.tif"


def test_main():
    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, raster)
    for key in ["count", "min", "max", "mean"]:
        assert key in stats[0]
    assert len(stats) == 2
    assert stats[0]["count"] == 75
    assert stats[1]["count"] == 50
    assert round(stats[0]["mean"], 2) == 14.66


# remove after band_num alias is removed
def test_band_alias():
    polygons = data_dir / "polygons.shp"
    stats_a = zonal_stats(polygons, raster)
    stats_b = zonal_stats(polygons, raster, band=1)
    with pytest.deprecated_call():
        stats_c = zonal_stats(polygons, raster, band_num=1)
    assert stats_a[0]["count"] == stats_b[0]["count"] == stats_c[0]["count"]


def test_zonal_global_extent():
    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, raster)
    global_stats = zonal_stats(polygons, raster, global_src_extent=True)
    assert stats == global_stats


def test_zonal_nodata():
    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, raster, nodata=0)
    assert len(stats) == 2
    assert stats[0]["count"] == 75
    assert stats[1]["count"] == 50


def test_doesnt_exist():
    nonexistent = data_dir / "DOESNOTEXIST.shp"
    with pytest.raises(ValueError):
        zonal_stats(nonexistent, raster)


def test_nonsense():
    polygons = data_dir / "polygons.shp"
    with pytest.raises(ValueError):
        zonal_stats("blaghrlargh", raster)
    with pytest.raises(OSError):
        zonal_stats(polygons, "blercherlerch")
    with pytest.raises(ValueError):
        zonal_stats(["blaghrlargh"], raster)


# Different geometry types
def test_points():
    points = data_dir / "points.shp"
    stats = zonal_stats(points, raster)
    # three features
    assert len(stats) == 3
    # three pixels
    assert sum([x["count"] for x in stats]) == 3
    assert round(stats[0]["mean"], 3) == 11.386
    assert round(stats[1]["mean"], 3) == 35.547


def test_points_categorical():
    points = data_dir / "points.shp"
    categorical_raster = data_dir / "slope_classes.tif"
    stats = zonal_stats(points, categorical_raster, categorical=True)
    # three features
    assert len(stats) == 3
    assert "mean" not in stats[0]
    assert stats[0][1.0] == 1
    assert stats[1][2.0] == 1


def test_lines():
    lines = data_dir / "lines.shp"
    stats = zonal_stats(lines, raster)
    assert len(stats) == 2
    assert stats[0]["count"] == 58
    assert stats[1]["count"] == 32


# Test multigeoms
def test_multipolygons():
    multipolygons = data_dir / "multipolygons.shp"
    stats = zonal_stats(multipolygons, raster)
    assert len(stats) == 1
    assert stats[0]["count"] == 125


def test_multilines():
    multilines = data_dir / "multilines.shp"
    stats = zonal_stats(multilines, raster)
    assert len(stats) == 1
    # can differ slightly based on platform/gdal version
    assert stats[0]["count"] in [89, 90]


def test_multipoints():
    multipoints = data_dir / "multipoints.shp"
    stats = zonal_stats(multipoints, raster)
    assert len(stats) == 1
    assert stats[0]["count"] == 3


def test_categorical():
    polygons = data_dir / "polygons.shp"
    categorical_raster = data_dir / "slope_classes.tif"
    stats = zonal_stats(polygons, categorical_raster, categorical=True)
    assert len(stats) == 2
    assert stats[0][1.0] == 75
    assert 5.0 in stats[1]


def test_categorical_map():
    polygons = data_dir / "polygons.shp"
    categorical_raster = data_dir / "slope_classes.tif"
    catmap = {5.0: "cat5"}
    stats = zonal_stats(
        polygons, categorical_raster, categorical=True, category_map=catmap
    )
    assert len(stats) == 2
    assert stats[0][1.0] == 75
    assert 5.0 not in stats[1]
    assert "cat5" in stats[1]


def test_specify_stats_list():
    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, raster, stats=["min", "max"])
    assert sorted(stats[0].keys()) == sorted(["min", "max"])
    assert "count" not in list(stats[0].keys())


def test_specify_all_stats():
    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, raster, stats="ALL")
    assert sorted(stats[0].keys()) == sorted(VALID_STATS)
    stats = zonal_stats(polygons, raster, stats="*")
    assert sorted(stats[0].keys()) == sorted(VALID_STATS)


def test_specify_stats_string():
    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, raster, stats="min max")
    assert sorted(stats[0].keys()) == sorted(["min", "max"])
    assert "count" not in list(stats[0].keys())


def test_specify_stats_invalid():
    polygons = data_dir / "polygons.shp"
    with pytest.raises(ValueError):
        zonal_stats(polygons, raster, stats="foo max")


def test_optional_stats():
    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, raster, stats="min max sum majority median std")
    assert stats[0]["min"] <= stats[0]["median"] <= stats[0]["max"]


def test_range():
    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, raster, stats="range min max")
    for stat in stats:
        assert stat["range"] == stat["max"] - stat["min"]
    ranges = [x["range"] for x in stats]
    # without min/max specified
    stats = zonal_stats(polygons, raster, stats="range")
    assert "min" not in stats[0]
    assert ranges == [x["range"] for x in stats]


def test_nodata():
    polygons = data_dir / "polygons.shp"
    categorical_raster = data_dir / "slope_classes.tif"
    stats = zonal_stats(
        polygons, categorical_raster, stats="*", categorical=True, nodata=1.0
    )
    assert stats[0]["majority"] is None
    assert stats[0]["count"] == 0  # no pixels; they're all null
    assert stats[1]["minority"] == 2.0
    assert stats[1]["count"] == 49  # used to be 50 if we allowed 1.0
    assert "1.0" not in stats[0]


def test_dataset_mask():
    polygons = data_dir / "polygons.shp"
    raster = data_dir / "dataset_mask.tif"
    stats = zonal_stats(polygons, raster, stats="*")
    assert stats[0]["count"] == 75
    assert stats[1]["count"] == 0


def test_partial_overlap():
    polygons = data_dir / "polygons_partial_overlap.shp"
    stats = zonal_stats(polygons, raster, stats="count")
    for res in stats:
        # each polygon should have at least a few pixels overlap
        assert res["count"] > 0


def test_no_overlap():
    polygons = data_dir / "polygons_no_overlap.shp"
    stats = zonal_stats(polygons, raster, stats="count")
    for res in stats:
        # no polygon should have any overlap
        assert res["count"] == 0


def test_all_touched():
    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, raster, all_touched=True)
    assert stats[0]["count"] == 95  # 75 if ALL_TOUCHED=False
    assert stats[1]["count"] == 73  # 50 if ALL_TOUCHED=False


def test_ndarray_without_affine():
    with rasterio.open(raster) as src:
        polygons = data_dir / "polygons.shp"
        with pytest.raises(ValueError):
            zonal_stats(polygons, src.read(1))  # needs affine kwarg


def _assert_dict_eq(a, b):
    """Assert that dicts a and b similar within floating point precision"""
    err = 1e-5
    for k in set(a.keys()).union(set(b.keys())):
        if a[k] == b[k]:
            continue
        try:
            if abs(a[k] - b[k]) > err:
                raise AssertionError(f"{k}: {a[k]} != {b[k]}")
        except TypeError:  # can't take abs, nan
            raise AssertionError(f"{a[k]} != {b[k]}")


def test_ndarray():
    with rasterio.open(raster) as src:
        arr = src.read(1)
        affine = src.transform

    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, arr, affine=affine)
    stats2 = zonal_stats(polygons, raster)
    for s1, s2 in zip(stats, stats2):
        _assert_dict_eq(s1, s2)
    with pytest.raises(AssertionError):
        _assert_dict_eq(stats[0], stats[1])
    assert stats[0]["count"] == 75
    assert stats[1]["count"] == 50

    points = data_dir / "points.shp"
    stats = zonal_stats(points, arr, affine=affine)
    assert stats == zonal_stats(points, raster)
    assert sum([x["count"] for x in stats]) == 3
    assert round(stats[0]["mean"], 3) == 11.386
    assert round(stats[1]["mean"], 3) == 35.547


def test_alias():
    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, raster)
    with pytest.deprecated_call():
        stats2 = raster_stats(polygons, raster)
    assert stats == stats2


def test_add_stats():
    polygons = data_dir / "polygons.shp"

    def mymean(x):
        return np.ma.mean(x)

    stats = zonal_stats(polygons, raster, add_stats={"mymean": mymean})
    for i in range(len(stats)):
        assert stats[i]["mean"] == stats[i]["mymean"]


def test_add_stats_prop():
    polygons = data_dir / "polygons.shp"

    def mymean_prop(x, prop):
        return np.ma.mean(x) * prop["id"]

    stats = zonal_stats(polygons, raster, add_stats={"mymean_prop": mymean_prop})
    for i in range(len(stats)):
        assert stats[i]["mymean_prop"] == stats[i]["mean"] * (i + 1)


def test_add_stats_prop_and_array():
    polygons = data_dir / "polygons.shp"

    def mymean_prop_and_array(x, prop, rv_array):
        # confirm that the object exists and is accessible.
        assert rv_array is not None
        return np.ma.mean(x) * prop["id"]

    stats = zonal_stats(
        polygons, raster, add_stats={"mymean_prop_and_array": mymean_prop_and_array}
    )
    for i in range(len(stats)):
        assert stats[i]["mymean_prop_and_array"] == stats[i]["mean"] * (i + 1)


def test_mini_raster():
    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, raster, raster_out=True)
    stats2 = zonal_stats(
        polygons,
        stats[0]["mini_raster_array"],
        raster_out=True,
        affine=stats[0]["mini_raster_affine"],
    )
    assert (
        stats[0]["mini_raster_array"] == stats2[0]["mini_raster_array"]
    ).sum() == stats[0]["count"]


def test_percentile_good():
    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, raster, stats="median percentile_50 percentile_90")
    assert "percentile_50" in stats[0].keys()
    assert "percentile_90" in stats[0].keys()
    assert stats[0]["percentile_50"] == stats[0]["median"]
    assert stats[0]["percentile_50"] <= stats[0]["percentile_90"]


def test_zone_func_has_return():
    def example_zone_func(zone_arr):
        return np.ma.masked_array(np.full(zone_arr.shape, 1))

    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, raster, zone_func=example_zone_func)
    assert stats[0]["max"] == 1
    assert stats[0]["min"] == 1
    assert stats[0]["mean"] == 1


def test_zone_func_good():
    def example_zone_func(zone_arr):
        zone_arr[:] = 0

    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, raster, zone_func=example_zone_func)
    assert stats[0]["max"] == 0
    assert stats[0]["min"] == 0
    assert stats[0]["mean"] == 0


def test_zone_func_bad():
    not_a_func = "jar jar binks"
    polygons = data_dir / "polygons.shp"
    with pytest.raises(TypeError):
        zonal_stats(polygons, raster, zone_func=not_a_func)


def test_percentile_nodata():
    polygons = data_dir / "polygons.shp"
    categorical_raster = data_dir / "slope_classes.tif"
    # By setting nodata to 1, one of our polygons is within the raster extent
    # but has an empty masked array
    stats = zonal_stats(polygons, categorical_raster, stats=["percentile_90"], nodata=1)
    assert "percentile_90" in stats[0].keys()
    assert [None, 5.0] == [x["percentile_90"] for x in stats]


def test_percentile_bad():
    polygons = data_dir / "polygons.shp"
    with pytest.raises(ValueError):
        zonal_stats(polygons, raster, stats="percentile_101")


def test_json_serializable():
    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(
        polygons, raster, stats=VALID_STATS + ["percentile_90"], categorical=True
    )
    try:
        json.dumps(stats)
        simplejson.dumps(stats)
    except TypeError:
        pytest.fail("zonal_stats returned a list that wasn't JSON-serializable")


def test_direct_features_collections():
    polygons = data_dir / "polygons.shp"
    features = read_features(polygons)
    collection = read_featurecollection(polygons)

    stats_direct = zonal_stats(polygons, raster)
    stats_features = zonal_stats(features, raster)
    stats_collection = zonal_stats(collection, raster)

    assert stats_direct == stats_features == stats_collection


def test_transform():
    with rasterio.open(raster) as src:
        arr = src.read(1)
        affine = src.affine
    polygons = data_dir / "polygons.shp"

    stats = zonal_stats(polygons, arr, affine=affine)
    stats2 = zonal_stats(polygons, arr, transform=affine.to_gdal())
    assert stats == stats2
    pytest.deprecated_call(zonal_stats, polygons, raster, transform=affine.to_gdal())


def test_prefix():
    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, raster, prefix="TEST")
    for key in ['count', 'min', 'max', 'mean']:
        assert key not in stats[0]
    for key in ['TESTcount', 'TESTmin', 'TESTmax', 'TESTmean']:
        assert key in stats[0]


def test_geojson_out():
    polygons = data_dir / "polygons.shp"
    features = zonal_stats(polygons, raster, geojson_out=True)
    for feature in features:
        assert feature['type'] == 'Feature'
        assert 'id' in feature['properties']  # from orig
        assert 'count' in feature['properties']  # from zonal stats


# do not think this is actually testing the line i wanted it to
# since the read_features func for this data type is generating
# the properties field
def test_geojson_out_with_no_properties():
    polygon = Polygon([[0, 0], [0, 1.5], [1, 1.5], [1, 2], [2, 2], [2, 0]])
    arr = np.array([
        [100, 1],
        [100, 1]
    ])
    affine = Affine(1, 0, 0,
                    0, -1, 2)

    stats = zonal_stats(polygon, arr, affine=affine, geojson_out=True)
    assert 'properties' in stats[0]
    for key in ['count', 'min', 'max', 'mean']:
        assert key in stats[0]['properties']

    assert stats[0]['properties']['mean'] == 50.5


# remove when copy_properties alias is removed
def test_copy_properties_warn():
    polygons = data_dir / "polygons.shp"
    # run once to trigger any other unrelated deprecation warnings
    # so the test does not catch them instead
    stats_a = zonal_stats(polygons, raster)
    with pytest.deprecated_call():
        stats_b = zonal_stats(polygons, raster, copy_properties=True)
    assert stats_a == stats_b


# -----------------------------------------------------------------------------
# nodata tests


def test_zonal_nodata():
    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, raster, nodata=0)
    assert len(stats) == 2
    assert stats[0]['count'] == 75
    assert stats[1]['count'] == 50


def test_all_nodata():
    polygons = data_dir / "polygons.shp"
    raster = data_dir / "all_nodata.tif"
    stats = zonal_stats(polygons, raster, stats=["nodata", "count"])
    assert stats[0]["nodata"] == 75
    assert stats[0]["count"] == 0
    assert stats[1]["nodata"] == 50
    assert stats[1]["count"] == 0



def test_some_nodata():
    polygons = data_dir / "polygons.shp"
    raster = data_dir / "slope_nodata.tif"
    stats = zonal_stats(polygons, raster, stats=["nodata", "count"])
    assert stats[0]["nodata"] == 36
    assert stats[0]["count"] == 39
    assert stats[1]["nodata"] == 19
    assert stats[1]["count"] == 31


# update this if nan end up being incorporated into nodata
def test_nan_nodata():
    polygon = Polygon([[0, 0], [2, 0], [2, 2], [0, 2]])
    arr = np.array([[np.nan, 12.25], [-999, 12.75]])
    affine = Affine(1, 0, 0, 0, -1, 2)

    stats = zonal_stats(
        polygon, arr, affine=affine, nodata=-999, stats="nodata count sum mean min max"
    )

    assert stats[0]["nodata"] == 1
    assert stats[0]["count"] == 2
    assert stats[0]["mean"] == 12.5
    assert stats[0]["min"] == 12.25
    assert stats[0]["max"] == 12.75


def test_some_nodata_ndarray():
    polygons = data_dir / "polygons.shp"
    raster = data_dir / "slope_nodata.tif"
    with rasterio.open(raster) as src:
        arr = src.read(1)
        affine = src.transform

    # without nodata
    stats = zonal_stats(polygons, arr, affine=affine, stats=["nodata", "count", "min"])
    assert stats[0]["min"] == -9999.0
    assert stats[0]["nodata"] == 0
    assert stats[0]["count"] == 75

    # with nodata
    stats = zonal_stats(
        polygons, arr, affine=affine, nodata=-9999.0, stats=["nodata", "count", "min"]
    )
    assert stats[0]["min"] >= 0.0
    assert stats[0]["nodata"] == 36
    assert stats[0]["count"] == 39


def test_transform():
    with rasterio.open(raster) as src:
        arr = src.read(1)
        affine = src.transform
    polygons = data_dir / "polygons.shp"

    stats = zonal_stats(polygons, arr, affine=affine)
    with pytest.deprecated_call():
        stats2 = zonal_stats(polygons, arr, transform=affine.to_gdal())
    assert stats == stats2


def test_prefix():
    polygons = data_dir / "polygons.shp"
    stats = zonal_stats(polygons, raster, prefix="TEST")
    for key in ["count", "min", "max", "mean"]:
        assert key not in stats[0]
    for key in ["TESTcount", "TESTmin", "TESTmax", "TESTmean"]:
        assert key in stats[0]


def test_geojson_out():
    polygons = data_dir / "polygons.shp"
    features = zonal_stats(polygons, raster, geojson_out=True)
    for feature in features:
        assert feature["type"] == "Feature"
        assert "id" in feature["properties"]  # from orig
        assert "count" in feature["properties"]  # from zonal stats


# do not think this is actually testing the line i wanted it to
# since the read_features func for this data type is generating
# the properties field
def test_geojson_out_with_no_properties():
    polygon = Polygon([[0, 0], [0, 0.5], [1, 1.5], [1.5, 2], [2, 2], [2, 0]])
    arr = np.array([[100, 1], [100, 1]])
    affine = Affine(1, 0, 0, 0, -1, 2)

    stats = zonal_stats(polygon, arr, affine=affine, geojson_out=True)
    assert "properties" in stats[0]
    for key in ["count", "min", "max", "mean"]:
        assert key in stats[0]["properties"]

    assert stats[0]["properties"]["mean"] == 34


# remove when copy_properties alias is removed
def test_copy_properties_warn():
    polygons = data_dir / "polygons.shp"
    # run once to trigger any other unrelated deprecation warnings
    # so the test does not catch them instead
    stats_a = zonal_stats(polygons, raster)
    with pytest.deprecated_call():
        stats_b = zonal_stats(polygons, raster, copy_properties=True)
    assert stats_a == stats_b


def test_nan_counts():
    from affine import Affine

    transform = Affine(1, 0, 1, 0, -1, 3)

    data = np.array([[np.nan, np.nan, np.nan], [0, 0, 0], [1, 4, 5]])

    # geom extends an additional row to left
    geom = "POLYGON ((1 0, 4 0, 4 3, 1 3, 1 0))"

    # nan stat is requested
    stats = zonal_stats(geom, data, affine=transform, nodata=0.0, stats="*")

    for res in stats:
        assert res["count"] == 3  # 3 pixels of valid data
        assert res["nodata"] == 3  # 3 pixels of nodata
        assert res["nan"] == 3  # 3 pixels of nans

    # nan are ignored if nan stat is not requested
    stats = zonal_stats(geom, data, affine=transform, nodata=0.0, stats="count nodata")

    for res in stats:
        assert res["count"] == 3  # 3 pixels of valid data
        assert res["nodata"] == 3  # 3 pixels of nodata
        assert "nan" not in res


# -----------------------------------------------------------------------------
# percent cover and latitude correction tests

def test_percent_cover_zonal_stats():
    polygon = Polygon([[0, 0], [0, 1.5], [1, 1.5], [1, 2], [2, 2], [2, 0]])

    arr = np.array([
        [100, 1],
        [100, 1]
    ])
    affine = Affine(1, 0, 0,
                    0, -1, 2)

    stats_options = 'min max mean count sum nodata'

    # run base case
    # includes cell that is only 50% covered
    stats_a = zonal_stats(polygon, arr, affine=affine, stats=stats_options)
    assert stats_a[0]['mean'] == 50.5

    # test selection
    # does not include cell that is only 50% covered
    stats_b = zonal_stats(polygon, arr, affine=affine, percent_cover_selection=0.75, percent_cover_scale=10, stats=stats_options)
    assert round(stats_b[0]['count'], 2) == 3
    assert round(stats_b[0]['mean'], 2) ==  34

    # test weighting
    stats_c = zonal_stats(polygon, arr, affine=affine, percent_cover_weighting=True, percent_cover_scale=10, stats=stats_options)
    assert round(stats_c[0]['count'], 1) == 3.5
    assert round(stats_c[0]['mean'], 1) == 43.4
    assert round(stats_c[0]['sum'], 1) == 152

    # check that percent_cover_scale is set to 10 when not provided by user
    stats_d = zonal_stats(polygon, arr, affine=affine, percent_cover_weighting=True, stats=stats_options)
    assert round(stats_d[0]['mean'], 2) == round(stats_c[0]['mean'], 2)

    # check invalid percent_cover_scale value
    with pytest.raises(Exception):
        zonal_stats(polygon, arr, affine=affine, percent_cover_selection=0.75, percent_cover_scale=0.5)

    # check invalid percent_cover_selection value
    with pytest.raises(Exception):
        zonal_stats(polygon, arr, affine=affine, percent_cover_selection='one', percent_cover_scale=10)


def test_percent_cover_after_point_feature():
    polygon = Polygon([[0, 0], [0, 1.5], [1, 1.5], [1, 2], [2, 2], [2, 0]])
    point = Point(0.5, 0.5)
    arr = np.array([[100, 1], [100, 1]])
    affine = Affine(1, 0, 0, 0, -1, 2)
    kwargs = dict(affine=affine, percent_cover_weighting=True,
                  percent_cover_scale=10, all_touched=True, stats="count mean")
    expected = zonal_stats(polygon, arr, **kwargs)[0]
    # a point disables percent cover for itself only, not for later features
    stats = zonal_stats([polygon, point, polygon], arr, **kwargs)
    assert stats[0] == stats[2] == expected


def test_latitude_correction():
    polygon = data_dir / "latitude_correction_polygon.shp"
    raster = data_dir / "latitude_correction_raster.tif"

    stats_with = zonal_stats(polygon, raster, stats="mean",
                             latitude_correction=True)

    stats_without = zonal_stats(polygon, raster, stats="mean",
                                latitude_correction=False)

    assert round(stats_with[0]['mean'], 3) == 25.963
    assert stats_without[0]['mean'] == 25


# -----------------------------------------------------------------------------
# test geom splits


def test_geom_split_invalid():
    polygons = data_dir / "polygons.shp"
    for i in ['minority', 'majority', 'median', 'std', 'unique', 'percentile_50']:
        with pytest.raises(Exception):
            zonal_stats(polygons, raster, limit=50, stats=i)
    with pytest.raises(Exception):
        zonal_stats(polygons, raster, limit=50, raster_out=True)
    with pytest.raises(Exception):
        zonal_stats(polygons, raster, limit=50, zone_func='function')



def test_geom_split_main():
    polygons = data_dir / "polygons.shp"
    stats0 = zonal_stats(polygons, raster, limit=50, stats="mean")
    assert 'count' not in stats0[0]
    stats1 = zonal_stats(polygons, raster)
    stats2 = zonal_stats(polygons, raster, limit=50)
    for key in ['count', 'min', 'max', 'mean']:
        assert key in stats1[0]
        assert key in stats2[0]
    assert len(stats1) == len(stats2) == 2
    assert stats1[0]['count'] == stats2[0]['count'] == 75
    assert stats1[1]['count'] == stats2[1]['count'] == 50
    assert stats1[0]['min'] == stats2[0]['min']
    assert stats1[0]['max'] == stats2[0]['max']
    assert round(stats1[0]['mean'], 2) == round(stats2[0]['mean'], 2) == 14.66
    all_valid_limit_stats = 'mean max min count sum range nodata nan'
    stats3 = zonal_stats(polygons, raster, limit=50, stats=all_valid_limit_stats)


def test_geom_split_range():
    polygons = data_dir / "polygons.shp"
    stats1 = zonal_stats(polygons, raster, stats="range")
    # range alone, and range alongside other stats, must aggregate across splits
    for stats_opt in ["range", "range sum", "range min max"]:
        stats2 = zonal_stats(polygons, raster, limit=10, stats=stats_opt)
        for s1, s2 in zip(stats1, stats2):
            assert s2["range"] == s1["range"]
    # min/max only used internally for range, so not output
    stats3 = zonal_stats(polygons, raster, limit=10, stats="range")
    assert "min" not in stats3[0] and "max" not in stats3[0]


def test_geom_split_zero_sum():
    polygon = Polygon([[0, 0], [0, 4], [4, 4], [4, 0]])
    arr = np.zeros((4, 4))
    affine = Affine(1, 0, 0, 0, -1, 4)
    stats1 = zonal_stats(polygon, arr, affine=affine, stats="sum count")
    stats2 = zonal_stats(polygon, arr, affine=affine, limit=4, stats="sum count")
    assert stats1[0]["count"] == stats2[0]["count"] == 16
    # valid pixels summing to zero must give 0, not None
    assert stats1[0]["sum"] == stats2[0]["sum"] == 0


def test_geom_split_categorical():
    polygons = data_dir / "polygons.shp"
    categorical_raster = data_dir / "slope_classes.tif"
    stats1 = zonal_stats(polygons, categorical_raster, categorical=True, all_touched=True)
    stats2 = zonal_stats(polygons, categorical_raster, percent_cover_weighting=True, categorical=True, limit=50, all_touched=True)
    assert len(stats1) == len(stats2) == 2
    assert stats1[0][1.0] == stats2[0][1.0]  == 95
    assert 5.0 in stats1[1] and 5.0 in stats2[1]


def test_geom_split_percent_cover():
    polygons = data_dir / "polygons.shp"
    stats1 = zonal_stats(polygons, raster, percent_cover_weighting=True)
    stats2 = zonal_stats(polygons, raster, limit=50, percent_cover_weighting=True)
    for key in ['count', 'min', 'max', 'mean']:
        assert key in stats1[0]
        assert key in stats2[0]
    assert len(stats1) == len(stats2) == 2
    assert round(stats1[0]['count'], 2) == round(stats2[0]['count'], 2) == 77.52
    assert round(stats1[1]['count'], 2) == round(stats2[1]['count'], 2) == 52.18
    assert stats1[0]['min'] == stats2[0]['min']
    assert stats1[0]['max'] == stats2[0]['max']
    assert round(stats1[0]['mean'], 2) == round(stats2[0]['mean'], 2) == 15.04


# -----------------------------------------------------------------------------
# optional tests


def test_zonal_stats_chunk_size_stats():
    """chunk_size= flows all the way through to _pyogrio_generator."""
    polygons = data_dir / "polygons.shp"
    default_stats = zonal_stats(polygons, raster)
    chunked_stats = zonal_stats(polygons, raster, chunk_size=1)
    assert default_stats == chunked_stats


# Optional tests
def test_geodataframe_zonal():
    gpd = pytest.importorskip("geopandas")

    polygons = data_dir / "polygons.shp"
    df = gpd.read_file(polygons)
    if not hasattr(df, "__geo_interface__"):
        pytest.skip("This version of geopandas doesn't support df.__geo_interface__")

    expected = zonal_stats(polygons, raster)
    assert zonal_stats(df, raster) == expected


# TODO #  gen_zonal_stats(<features_without_props>)
# TODO #  gen_zonal_stats(stats=nodata)
# TODO #  gen_zonal_stats(<raster with non-integer dtype>)
# TODO #  gen_zonal_stats(transform AND affine>)


@pytest.mark.parametrize("use_file", [False, True])
@pytest.mark.parametrize("has_nan", [False, True])
@pytest.mark.filterwarnings(
    "error:Warning.*converting a masked element to nan:UserWarning"
)
def test_empty_rasterization_counts(tmp_path, use_file, has_nan):
    transform = Affine(1, 0, 0, 0, -1, 2)
    polygon = Polygon([(0.1, 0.1), (0.2, 0.1), (0.2, 1.9), (0.1, 1.9)])
    array = np.array([[np.nan if has_nan else 1, 2], [3, -999]])
    original = array.copy()
    source = array
    if use_file:
        source = tmp_path / "thin.tif"
        with rasterio.open(
            source,
            "w",
            driver="GTiff",
            height=2,
            width=2,
            count=1,
            dtype=array.dtype,
            transform=transform,
            crs="EPSG:4326",
            nodata=-999,
        ) as dataset:
            dataset.write(array, 1)

    stats = zonal_stats(
        polygon,
        source,
        affine=transform,
        nodata=-999,
        stats="count nodata nan min max mean",
    )[0]
    assert stats == {
        "count": 0,
        "nodata": 0,
        "nan": 0,
        "min": None,
        "max": None,
        "mean": None,
    }
    assert type(stats["count"]) is int
    assert type(stats["nodata"]) is float

    # No pixel center is inside the thin strip; all_touched selects column zero.
    touched = zonal_stats(
        polygon,
        source,
        affine=transform,
        nodata=-999,
        stats="count nodata nan min max mean",
        all_touched=True,
    )[0]
    assert touched == {
        "count": 1 if has_nan else 2,
        "nodata": 0,
        "nan": int(has_nan),
        "min": 3 if has_nan else 1,
        "max": 3,
        "mean": 3 if has_nan else 2,
    }
    np.testing.assert_array_equal(array, original)


@pytest.mark.parametrize("stat", ["nodata", "nan"])
@pytest.mark.filterwarnings(
    "error:Warning.*converting a masked element to nan:UserWarning"
)
def test_empty_rasterization_optional_count(stat):
    array = np.array([[np.nan, 2], [3, -999]])
    polygon = Polygon([(0.1, 0.1), (0.2, 0.1), (0.2, 1.9), (0.1, 1.9)])
    result = zonal_stats(
        polygon, array, affine=Affine(1, 0, 0, 0, -1, 2), nodata=-999, stats=stat
    )
    assert result == [{stat: 0}]


@pytest.mark.filterwarnings(
    "error:Warning.*converting a masked element to nan:UserWarning"
)
def test_empty_rasterization_geojson_extra_stats():
    polygon = Polygon([(0.1, 0.1), (0.2, 0.1), (0.2, 1.9), (0.1, 1.9)])
    feature = {
        "type": "Feature",
        "geometry": polygon.__geo_interface__,
        "properties": {"name": "thin"},
    }
    result = zonal_stats(
        [feature],
        np.array([[np.nan, 2], [3, -999]]),
        affine=Affine(1, 0, 0, 0, -1, 2),
        nodata=-999,
        stats="count nodata nan",
        categorical=True,
        geojson_out=True,
        add_stats={
            "selected": lambda _values, _properties, selected: int(selected.sum())
        },
    )[0]
    assert result["properties"] == {
        "name": "thin",
        "count": 0,
        "nodata": 0,
        "nan": 0,
        "selected": 0,
    }
