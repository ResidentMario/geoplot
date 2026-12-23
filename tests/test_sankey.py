import geopandas as gpd
import geoplot as gplt
import geoplot.crs as gcrs
import matplotlib.pyplot as plt
import pytest
from shapely.geometry import LineString


@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize("options, expected", [({}, "-"), ({"linestyle": "-."}, "-.")])
def test_sankey_linestyle(projected, options, expected):
    roads = gpd.GeoDataFrame(geometry=[LineString([(-77, 38), (-76, 39)])])
    projection = gcrs.AlbersEqualArea() if projected else None
    ax = gplt.sankey(roads, projection=projection, **options)
    try:
        ax.figure.canvas.draw()
        if not projected:
            assert ax.lines[0].get_linestyle() == expected
    finally:
        plt.close(ax.figure)
