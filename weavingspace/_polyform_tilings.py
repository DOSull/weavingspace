"""MIT License.

Copyright (c) 2021-26 David O'Sullivan & Luke Bergmann

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import itertools
import string
from collections.abc import Iterable

import geopandas as gpd
import numpy as np
import shapely.affinity as affine
import shapely.geometry as geom

from weavingspace import tiling_utils

"""Collection of functions to setup tilings that can be specified based on
polyforms. See https://geospatialstuff.com/posts/2026/12/04/ for an explanation
(based on an earlier iteration of the code).

Important sources:

Beauquier D and M Nivat. 1991. On translating one polyomino to tile the plane.
Discrete & Computational Geometry 6(4) 575–592. doi: 10.1007/BF02574705

Winslow, A. 2015. An optimal algorithm for tiling the plane with a translated
polyomino. In Algorithms and Computation, K Elbassioni, K Makino (eds.).
Springer Berlin Heidelberg. doi: 10.1007/978-3-662-48971-0_1
"""

R3 = 3 ** 0.5

# sequence a b c... z aa ab ac ... zz for assigning to tile_id attribute
TILE_IDS = [
  *string.ascii_lowercase,
  *["".join(x) for x in itertools.product(
    string.ascii_lowercase, string.ascii_lowercase)]
]

FORMS = {
  "triangle": {
    "form1": ((-1,-1), (0, 1), (1, -1)),
    "form2": ((-1, 1), (0, -1), (1, 1)),
    "dx": 1, "dy": 2,
    "jx": 0,
    "sfx": 4 / R3, "sfy": 2,
  },
  "square": {
    "form1": ((0, 0), (0, 1), (1, 1), (1, 0)),
    "form2": ((0, 0), (0, 1), (1, 1), (1, 0)),
    "dx": 1, "dy": 1,
    "jx": 0,
    "sfx": 1, "sfy": 1,
  },
  "hexagon": {
    "form1": ((-1, -1), (-1, 1), (0, 2), (1, 1), (1, -1), (0, -2)),
    "form2": ((-1, -1), (-1, 1), (0, 2), (1, 1), (1, -1), (0, -2)),
    "dx": 2, "dy": 3,
    "jx": 1,
    "sfx": 1 / R3, "sfy": 1 / 3,
  },
}

def _setup_tile_unit(unit:"TileUnit") -> str|None:
  if (unit.form is None or
      unit.form.lower() not in FORMS):
    return "Please specify 'triangle', 'square', or 'hexagon' form."
  if (unit.pattern is None):
    return "Please specify a polyform pattern."
  polyform, forms = get_polyform(FORMS[unit.form], unit.pattern)
  ids = [x for x in itertools.chain.from_iterable(unit.pattern) if x]
  vecs = get_translation_vectors(polyform)
  unit.tiles = gpd.GeoDataFrame(
    geometry = gpd.GeoSeries(forms),
    data = {"tile_id": [TILE_IDS[i-1] for i in ids]})
  unit.tiles = unit.tiles.dissolve(by = "tile_id", as_index = False)
  unit.tiles.geometry = gpd.GeoSeries([
    tiling_utils.get_clean_polygon(p) for p in unit.tiles.geometry])
  bb = unit.tiles.geometry.total_bounds
  cxy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
  sf = unit.spacing / (len(forms) ** 0.5)
  sfx, sfy = FORMS[unit.form]["sfx"], FORMS[unit.form]["sfy"]
  unit.tiles.geometry = (unit.tiles.geometry
    .translate(-cxy[0], -cxy[1])
    .scale(sf * sfx, sf * sfy, origin = (0, 0)))
  unit.setup_vectors((sfx * sf * vecs[0][0], sfy * sf * vecs[0][1]),
                     (sfx * sf * vecs[1][0], sfy * sf * vecs[1][1]))
  unit.prototile = unit.get_prototile_from_vectors()
  unit._setup_regularised_prototile(override = True)
  return None


def get_polyform(
    shape:dict,
    pattern:tuple[tuple[int]]) -> tuple[geom.Polygon,list[geom.Polygon]]:
  """Return a polyform and a list of the elements that form it.

  Example: get_polyform(SQUARE, ((0,1,0),(1,1,1),(0,1,0))) will yield a cross
  shaped polyomino and the five squares forming it.

  Args:
    shape(dict): dictionary with parameters specifying the base form.
    pattern(tuple[tuple[int]]): tuple of tuples of integers, which form a grid
      labelled such that 0 is an absent form, and any other integer is present
      in the desired polyform, and will be dissolved with other forms based on
      value of the integer.

  Returns:
    tuple[geom.Polygon,list[geom.Polygon]]: the requested polyform, and a list
      of its constituent forms.

  """
  s1, s2 = shape["form1"], shape["form2"]
  forms = [
    affine.translate(geom.Polygon(s1) if (i + j) % 2 == 1 else geom.Polygon(s2),
      j * shape["dx"] + (shape["jx"] if i % 2 == 0 else 0), -i * shape["dy"])
    for i, j in zip(*np.where(pattern), strict = True)]
  polyform = gpd.GeoSeries(forms).union_all()
  return polyform, forms


def get_boundary_word(polyform:geom.Polygon) -> tuple[tuple[int,int]]:
  """Return sequence of integer vectors that delineate boundary of polyform.

  Args:
    polyform(geom.Polygon): polyform for which boundary is requested.

  Returns:
    tuple[tuple[int,int]]: integer pairs for vectors delineating boundary of the
      polyform

  """
  return tuple([
    (int(xy1[0] - xy0[0]), int(xy1[1] - xy0[1]))
    for xy0, xy1 in itertools.pairwise(polyform.exterior.coords)
  ])


def cycle_list(L:Iterable, offset:int) -> tuple:
  """Return sequence cycled forward by offset.

    cycle_list([9, 10, 11, 12], 3 -> [12, 9, 10, 11]

  Args:
    L(Iterable): sequence to be cycled.
    offset(int): steps to offset returned list.

  Returns:
    (tuple): supplied sequence offset as requested.

  """
  return tuple([*L[offset:], *L[:offset]])  # noqa: C409


def get_sublists(L:Iterable, breaks:tuple[int]) -> tuple[tuple]:
  """Return sequence sliced at specified breaks into a sequence of subsequences.

  Note: leading 0 index is inserted and so is not required to be supplied.

  Args:
    L(Iterable): sequence to slice.
    breaks(tuple[int]): where to make the breaks.

  Returns:
    tuple[tuple]: sequence of subsequences.

  """
  return tuple(tuple(L[i:j]) for i, j in itertools.pairwise([0, *breaks]))


def get_list_halves(L:Iterable) -> tuple[tuple,tuple]:
  """Return sequence split at its halfway point as two subsequences.

  Args:
    L(Iterable): sequence to split.

  Returns:
    tuple[tuple,tuple]: two subsequences of the original sequence

  """
  return get_sublists(L, [len(L) // 2, len(L)])


def get_factor_lengths(n:int) -> tuple[tuple[int]]:
  """Return sequence of possible 2 and 3 partitions of n items.

    get_factor_lengths(4) -> ((3,1), (2,2), (1,3), (2,1,1), (1,2,1), (1,1,2))

  Result is 'front-loaded' with longer lengths first (not optimised).

  Args:
    n(int): how many elements to be partitioned.

  Returns:
    tuple[tuple[int]]: sequence of sequence of lengths of possible partitions of
      n elements.

  """
  return [
    *[x[::-1] for x in itertools.product(*([range(1, n+1)] * 2)) 
              if sum(x) == n],
    *[x[::-1] for x in itertools.product(*([range(1, n+1)] * 3))
              if sum(x) == n]]


def are_opposite(x:tuple[tuple[int,int]], y:tuple[tuple[int,int]]) -> bool:
  """Return true if x and y are opposite sequences of vectors.

  x and y must be opposite both in sequence, and at level of each vector. E.g.,

    are_opposite(((1,0),(0,1)), ((-1,0),(0,-1))) -> False - elements are
    opposite, but not in reverse order.

    are_opposite(((1,0),(0,1)), ((0,-1),(-1,0))) -> True - elements are opposite
    and in reverse order.

  Args:
    x(tuple[tuple[int,int]]): sequence of integer pairs.
    y(tuple[tuple[int,int]]): sequence of integer pairs.

  Returns:
    bool: True if x and y are opposite as defined above.

  """
  return all(ab[0][0] == -ab[1][0] and
             ab[0][1] == -ab[1][1]
             for ab in zip(x, y[::-1], strict = True))


def is_polyform_tileable(
    polyform:geom.Polygon) -> tuple[int,tuple[int],tuple[int]]|None:
  """Return items to tile polyform if it is tileable, else None.

  Checks for a valid Beauqier-Nivat factorisation of the polyform's boundary.
  See https://geospatialstuff.com/posts/2026/12/04/ and

  Winslow A. 2015. An optimal algorithm for tiling the plane with a translated
  polyomino. In Algorithms and Computation, K Elbassioni, K Makino (eds.).
  Springer Berlin Heidelberg. doi: 10.1007/978-3-662-48971-0_1

  which provides a clearer description of the idea than the source:

  Beauquier D and M Nivat. 1991. On translating one polyomino to tile the plane.
  Discrete & Computational Geometry 6(4) 575–592. doi: 10.1007/BF02574705

  Args:
    polyform(geom.Polygon): polyform to check.

  Returns:
    tuple[int,tuple[int],tuple[int]]|None: if not tileable, then None, else an
      offset position, factor lengths, and breaks in polyform BN-factorisation.

  """
  boundary = get_boundary_word(polyform)
  n = len(boundary)
  factor_lengths = get_factor_lengths(n // 2)
  for lengths in factor_lengths:
    breaks = tuple(itertools.accumulate(lengths))
    for offset in range(n):
      cycled = cycle_list(boundary, offset)
      boundary1, boundary2 = get_list_halves(cycled)
      factors1 = get_sublists(boundary1, breaks)
      factors2 = get_sublists(boundary2, breaks)
      if all(are_opposite(f1, f2)
             for f1, f2 in zip(factors1, factors2, strict = True)):
        return offset, lengths, breaks
  return None


def get_translation_vectors(
    polyform:geom.Polygon) -> tuple[tuple[int,int],tuple[int,int]]:
  """Return two vectors by which supplied polyform can be tiled.

  If polyform is not tileable, vectors defining its bounding box are returned as
  a fallback.

  Args:
    polyform(geom.Polygon): polyform shape.

  Returns:
    tuple[tuple[int,int],tuple[int,int]]: a pair of translation vectors.

  """
  test_result = is_polyform_tileable(polyform)
  if test_result is None:
    bb = polyform.bounds
    return ((bb[2] - bb[0], 0), (0, bb[3] - bb[1]))
  offset, lengths, breaks = test_result
  coords = cycle_list(tuple(polyform.exterior.coords)[:-1], offset)
  n = len(coords)
  half = n // 2
  breaks = list(itertools.accumulate(lengths))
  xy0 = coords[breaks[0] % n]
  xy1 = coords[(breaks[0] + half - lengths[0]) % n]
  xy2 = coords[breaks[1] % n]
  xy3 = coords[(breaks[1] + half - lengths[1]) % n]
  return ((xy1[0] - xy0[0], xy1[1] - xy0[1]),
          (xy3[0] - xy2[0], xy3[1] - xy2[1]))
