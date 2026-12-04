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

from __future__ import annotations

import copy
import inspect
import itertools
import string
from collections import defaultdict
from typing import TYPE_CHECKING, NamedTuple

import geopandas as gpd
import networkx as nx
import numpy as np
import shapely.affinity as affine
import shapely.geometry as geom

from weavingspace import (
  Edge,
  # Symmetries,
  Tile,
  Tileable,
  Vertex,
  tiling_utils,
)

if TYPE_CHECKING:
  from collections.abc import Callable

"""Classes for working with topology of tilings.

The `Topology` classes enable extraction of the topological structure of
`weavingspace.tileable.Tileable` objects so that geometric edits of tiles can be
carried out while retaining tileability. The Topology object that is supported
is not a 'backing' data structure for our Tileable objects. It might become that
in time, at present usage is

    tile = TileUnit(...)
    topology = Topology(tile)
    topology = topology.transform_*(...)
    new_tile = topology.tileable

A Topology plot function helps a user see what they are doing, because how edges
and vertices are labelled as tile equivalence classes is part of the process.

Topology relies on the Vertex, Edge, and Tile classes in weavingspace.element.py
These classes do not precisely represent mathematical distinctions between
tiling vertices and tile corners, or between tiling edges and tile sides.

IMPORTANT: only the Topology class directly references collections of Vertex,
Edge, and Tile objects, while the latter hold a single reference back to their
containing Topology instance. This limits circular references, making 
copy.deepcopy-ing a Topology object possible. All references in Vertex, Edge,
and Tile are by IDs, which are assigned to objects as instances are created
during Topology construction. This makes for more work maintaining consistency
if things change during construction.

ALSO IMPORTANT: Referencing by IDs speeds code up considerably since maintaining
and searching collections of simple data types like ints is quicker than doing
so for collections of complex objects.
"""

# All two letter pairs of the alphabet for labelling: this many labels should
# never be needed!
LABELS = \
  list(string.ascii_uppercase) + ["".join(x) for x in
   itertools.product(
    list(string.ascii_uppercase),
    list(string.ascii_uppercase))]
labels = \
  list(string.ascii_lowercase) + ["".join(x) for x in
   itertools.product(
    list(string.ascii_lowercase),
    list(string.ascii_lowercase))]

class CheckPoint(NamedTuple):
  """Convenience wrapper for checkpoint data."""

  xy: tuple[float, float]
  """Map space coordinates of the point."""
  id: str
  """A unique ID of form v#, e#, or t# - NOT the same ID as that of object."""
  species: int
  """A crude identifier of geometrically different elements"""


class Isometry:
  """Convenience wrapper for a found isometry."""

  type: str
  angle: float
  centre: tuple[float]

  def __init__(self, _type: str, _angle: float, _centre: tuple[float]):
    self.type = _type      # "rotation" or "reflection"
    self.angle = _angle    # angle or rotation or of mirror
    self.centre = _centre  # centre of rotation, or point on mirror line

  def __str__(self) -> str:
    return " ".join([f"{self.type} {np.degrees(self.angle):.1f}º",
                     f"({self.centre[0]:.1f}, {self.centre[1]:.1f})"])

  def __repr__(self) -> str:
    return str(self)


class Topology:
  """Class to construct topology of a Tileable object.

  Not a stable final representation, i.e., some attributes are used during
  construction, and may not be valid when construction is complete. The primary
  point of construction is simply to label tiles, vertices, and edges by their
  transitivity class, information which can then be used by the
  `transform_geometry()` methods to construct new Tileables.

  NOTE: It is important that Tileable.get_local_patch return elements in
  translated copies in consistent sequence, i.e. if there are (say) four tiles,
  the local patch should be 1 2 3 4 1 2 3 4 1 2 3 4 ... This ensures that
  self.tiles[i % n_tiles] references the core unit Tile corresponding to
  self.tiles[i].
  """

  tileable: Tileable = None
  """Tileable on which the topology will be based."""
  tiles: dict[int:Tile]
  """dictionary of Tiles in the topology. Initially we use polygons returned by
  Tileable.get_local_patch to 'scaffold' building the topology and then throw
  them away and use the Tileable's vectors to identify symmetries thereafter"""
  n_tiles: int
  """number of tiles in base Tileable (retained for convenience)"""
  points: dict[int:Vertex]
  """dictionary of all points (vertices and corners) in the tiling, keyed by
  Vertex ID"""
  dual_centres: list[int]
  """list of IDs of vertices that can yield a dual tiling."""
  edges: dict[int:Edge]
  """dictionary of tiling edges, keyed by Edge ID"""
  edges_by_corners: dict[tuple[int,...]:Edge]
  """dictionary of tiling edges keyed by corner list tuples"""
  reducer: Callable
  """function to project Euclidean coordinates to fractional part of their
  coordinates in basis vector space, i.e., where those coordinates are in the
  base tiling parallelogram"""
  check_points: dict
  """dictionary of points derived from tile elements used for symmetry checking
  keyed by projected location in basis vector coordinate space"""
  isometries: set[Isometry]
  """symmetries of the tiling identified during Topology construction"""
  orbits: defaultdict[set[str]] = None
  """assignment of element ids to orbits under tiling symmetries"""
  tile_transitivity_classes: list[list[str]]
  """list of lists of tile IDs in each transitivity class"""
  vertex_transitivity_classes: list[list[str]]
  """list of lists of vertex IDs in each transitivity class"""
  edge_transitivity_classes: list[list[str]]
  """list of lists of edge IDs in each transitivity class"""
  debug: dict[str,int]|None = 0
  """level of detail requested in debug messages"""


  def __init__(self, unit: 
               Tileable|None = None, 
               debug: dict[str,int]|None = None) -> None:
    """Class constructor.

    Initialisation by Topology(None) allows for step-by-step construction for
    debugging. The order of initialisation steps is obvious enough, but also
    fragile to changes, so take care when considering changes.

    Args:
      unit (Tileable): Tileable whose topology is required.
      debug (bool): detail required in debugging information.

    """
    self.tiles = {}
    self.points = {}
    self.edges = {}
    self.edges_by_corners = {}
    self.debug = {}
    if unit is not None:
      self.tileable = unit
      self.n_tiles = self.tileable.tiles.shape[0]
      self.debug = {
        k: 0 if debug is None or k not in debug else debug[k]
        for k in ["vertices", "tiles", "edges", "rotations", "reflections"]}
      self._setup_reducer()
      self._initialise_points_into_tiles(self.debug["vertices"])
      self._setup_vertex_tile_relations(self.debug["tiles"])
      self._tag_vertices()
      self._setup_edges(self.debug["edges"])
      self._cleanup_after_initialisation()
      self._check_rotations(self.debug["rotations"])
      self._check_reflections(self.debug["reflections"])
      self._label_elements()


  def __str__(self) -> str:
    """Return string representation of this Topology.

    Returns:
      str: a message that recommends examining the tiles, points and edges
        attributes.

    """
    return (f"""Topology of Tileable with {self.n_tiles} tiles.\n
            Examine .tiles, .points and .edges for more details.""")


  def __repr__(self) -> str:
    return str(self)


  def _setup_reducer(self) -> None:
    """Set a function to get coordinates in unit basis vector space.

    The function projects coordinates in the map space onto 'residual'
    coordinates in a unit square ([0,1],[0,1]), which are locations in the
    vector-basis space of the tiling. Locations at the same position within
    Tileables across a map have the same location in the projected space, and
    this equivalence can be used to detect orbits in a tiling's symmetries.

    Returned coordinates are rounded so that tuple is a useable hash code.
    """
    basis = np.transpose(np.array(
      self.tileable.get_vectors()[:2], dtype = float))
    inverse = np.linalg.inv(basis)
    scale = int(np.floor(np.log10(
      np.sqrt(self.tileable.prototile.geometry[0].area))))
    def reducer(pt: tuple[float,float]) -> tuple[float,float]:
      result = inverse @ np.array([pt[0], pt[1]], dtype = float)
      fraction = result - np.floor(result)
      fraction = np.where(fraction > 1 - 1e-5, 0, fraction)
      return (float(round(fraction[0], max(6 - scale, 0))),
              float(round(fraction[1], max(6 - scale, 0))))
    self.reducer = reducer


  def _initialise_points_into_tiles(self, debug:int = 0) -> None:
    """Set up dictionary of unique point locations and assign to Tiles.

    As corners of tiles are encountered they are checked to see if they have
    already been added to the Topology.points dictionary. If not they are added.
    If previously added, the ID of that point is added to the corners list of
    current tile.

    Args:
      debug (int): verbosity of debugging messages.

    """
    if debug > 0:
      print("Initialising points into tiles...")
    shapes = self.tileable.get_local_patch(r = 1, include_0 = True).geometry
    shapes = [tiling_utils.get_clean_polygon(s) for s in shapes]
    labels = list(self.tileable.tiles.tile_id) * (len(shapes) // self.n_tiles)
    ids = range(len(shapes))
    which_shapes = [any(s1.distance(s2) < tiling_utils.RESOLUTION
                    for s1 in shapes[:self.n_tiles])
                    for s2 in shapes]
    shapes = [s for tf, s in zip(which_shapes, shapes, strict = True) if tf]
    labels = [L for tf, L in zip(which_shapes, labels, strict = True) if tf]
    ids = [i for tf, i in zip(which_shapes, ids, strict = True) if tf]
    for i, shape, label in (zip(ids, shapes, labels, strict = True)):
      centre = tiling_utils.get_incentre(shape)
      centre = (round(centre.x, 5), round(centre.y, 5)) # so it is hashable
      tile = Tile(self, i, label) # initialise an empty Tile
      self.tiles[tile.ID] = tile
      corners = tiling_utils.get_corners(shape, repeat_first = False)
      for c in corners:
        existing_vertex = False
        for v in self.points.values():
          if c.distance(v.geometry) <= 2 * tiling_utils.RESOLUTION:
            if debug > 1:
              print(f"Adding existing Vertex {v} to Tile {i}")
            v.dual_corners.add(centre)
            tile.corners.append(v.ID)
            existing_vertex = True
            break
        if not existing_vertex:
          v = self.add_vertex(c)
          v.dual_corners.add(centre)
          tile.corners.append(v.ID)
          if debug > 1:
            print(f"Adding new Vertex {v} to Tile {i}")


  def _setup_vertex_tile_relations(self, debug:int = 0) -> None:
    """Determine relations between vertices and tiles.

    In particular vertices along tile edges that are not yet in their list of
    vertices are added. This is based on tiles in radius 1 patch, so vertices
    induced in tiles on perimeter can be identified. Meanwhile vertex lists of
    incident tiles and neighbours are set up.

    Args:
      debug (int): verbosity of debugging messages.

    """
    if debug > 0:
      print("Initialising vertex-tile relations...")
    for tile in self.tiles.values():
      if debug > 1:
        print(f"Checking for vertices incident on Tile {tile.ID}")
      # need current shape (not yet set) to check for incident vertices
      shape = geom.Polygon([c.geometry for c in tile.get_corners()])
      tile_centre = tiling_utils.get_incentre(shape)
      tile_centre = (round(tile_centre.x, 5), round(tile_centre.y, 5))
      # get points incident on tile boundary, not already in tile corners
      new_points = [v for v in self.points.values()
                    if v.ID not in tile.corners and
                    v.geometry.distance(shape) <= 2 * tiling_utils.RESOLUTION]
      # iterate over sides of tile to see which side vertex is incident on
      corners = []
      for c1, c2 in tile.get_corner_pairs():
        to_insert = []
        if len(new_points) > 0:
          if debug > 2:
            print(f"{[v.ID for v in new_points]} incident on tile")
          ls = geom.LineString([self.points[c1].centre, self.points[c2].centre])
          to_insert = [
            v for v in new_points
            if v.geometry.distance(ls) <= 2 * tiling_utils.RESOLUTION]
          if len(to_insert) > 0:
            # sort by distance along side
            d_along = sorted([(ls.line_locate_point(v.geometry), v)
                              for v in to_insert], key = lambda x: x[0])
            to_insert = [v.ID for d, v in d_along]
        all_points = [c1, *to_insert, c2]
        for (v1, v2) in itertools.pairwise(all_points):
          self.points[v1].add_tile(tile.ID)
          self.points[v1].add_neighbour(v2)
          self.points[v1].dual_corners.add(tile_centre)
          if debug > 2:
            print(f"Adding Tile {tile.ID}, neighbour Vertex{v2} to Vertex {v1}")
        corners.extend(all_points[:-1])
      if debug > 1:
        print(f"Setting corners of Tile {tile.ID} to {corners}")
      tile.corners = corners
      tile.set_shape_from_corners()


  def _tag_vertices(self) -> None:
    """Tag vertices known to be tiling vertices (not just corners) as such."""
    for v in self.points.values():
      v.is_tiling_vertex = len(v.neighbours) > 2


  def _setup_edges(self, debug:int = 0) -> None:
    """Set up tiling edges.

    Edges are created by traversing tile corner lists. Edges are stored once
    only by checking for edges in reverse direction already stored. Edge right
    and left tiles are initialised. Finally tile edge direction lists are set.

    Args:
      debug (int): verbosity of debugging messages.

    """
    if debug > 0:
      print("Initialising edges...")
    for tile in self.tiles.values():
      self._process_tile_edges(tile, debug)
    for e in self.edges.values():
      if e.left_tile is None and e.corners[::-1] in self.edges_by_corners:
        e.left_tile = self.edges_by_corners[e.corners::-1].right_tile
      e.set_geometry()
      e.set_centre()


  def _process_tile_edges(self, tile:Tile, debug:int = 0) -> None:
    """Add a single tile to Topology.

    This function split out to facilitate step-by-step notebook debugging.

    """
    if debug > 1:
      print(f"Adding edges from Tile {tile.ID}")
    tile.edges = []
    vertices = tile.get_corners()
    if len(vertices) > 1:
      for v1, v2 in zip(vertices, [*vertices[1:], *vertices[:1]], strict = True):
        corners = tuple(c for c in tile.get_corner_IDs_between(v1.ID, v2.ID))
        if debug > 2:
          print(f"Checking for edge {corners=}")
        if corners not in self.edges_by_corners:
          # check for reverse edge already stored
          r_corners = corners[::-1]
          if debug > 2:
            print(f"Checking for reverse edge {r_corners=}")
          if r_corners in self.edges_by_corners:
            # if it is, then set left_tile and add to tile edges
            e = self.edges_by_corners[r_corners]
            e.left_tile = tile.ID
            if debug > 2:
              print(f"FOUND reverse edge {r_corners} left={tile.ID} right={e.right_tile}")
            tile.edges.append(e.ID)
          else:
            if debug > 2:
              print(f"Adding new_edge {corners} to Tile {tile.ID} right={tile.ID}")
            e = self.add_edge(corners)
            e.right_tile = tile.ID
            tile.edges.append(e.ID)
    # set edge direction information in tile
    tile.set_edge_directions()


  def _cleanup_after_initialisation(self) -> None:
    """Remove tiles, vertices, edges not longer needed.

    First set species attribute of all tiles, vertices and edges. Then whittle
    elements back to minimal unique set based on translation vectors. Use these
    to construct check points for symmetry checking.
    """
    for t in self.tiles.values():
      if self.n_tiles > t.ID:
        t._set_species()
      else: # tile species known from initial labelling
        t.species = self.tiles[t.ID % self.n_tiles].species
    for v in self.points.values():
      v._set_species()
    for e in self.edges.values():
      e._set_species()
    uniques = self._get_uniques()
    # reduce tiles down to the uniques just identified
    self.tiles = {t.ID: t for t in uniques if isinstance(t, Tile)}
    # and vertices and edges down to those incident on the tiles - this is a
    # minimal set, but we keep them all for geometry transformation and for
    # more human-readable labelled diagrams of the tileable unit
    self.points = {v.ID: v for v in self.vertices_in_tiles(self.tiles)}
    self.edges = {e.ID: e for e in self.edges_in_tiles(self.tiles)}
    # build checkpoints dictionary from what's left - this is a minimal set
    # to be used in symmetry checking
    self.check_points = {}
    self._add_check_points(self.points, "v")
    self._add_check_points(self.edges, "e")
    self._add_check_points(self.tiles, "t")
    self.isometries = set()
    self._setup_orbits()


  def _get_uniques(self) -> list[Tile|Vertex|Edge]:
    """Return list of unique elements based on tiling coords of centres."""
    uniques = defaultdict(list)
    for t in self.tiles.values():
      xy = self.reducer(t.centre)
      uniques[xy].append(t)
    for v in self.points.values():
      xy = self.reducer(v.centre)
      if xy in uniques and not isinstance(uniques[xy][0], Vertex):
        # this shouldn't happen!
        continue
      uniques[xy].append(v)
    for e in self.edges.values():
      xy = self.reducer(e.centre)
      if xy in uniques and not isinstance(uniques[xy][0], Edge):
        # this CAN happen if an edge in the 'outer ring' that should be
        # be broken at a vertex that isn't present in the tiles used in
        # initialisation has its indicative centre at a vertex location!
        continue
      uniques[xy].append(e)
    # only want the first one in each list
    return [x[0] for x in uniques.values()]


  def _add_check_points(self,
                        elements: dict[Vertex|Edge|Tile],
                        prefix: str) -> None:
    """Add dictionary of elements to check points dictionary."""
    for e in elements.values():
      xy0 = e.centre
      xy = self.reducer(xy0)
      self.check_points[xy] = CheckPoint(xy0, f"{prefix}{e.ID}", e.species)


  def _setup_orbits(self) -> None:
    """Initialise all elements into their own singleton orbit.

    This ensures no isolates are left after symmetry checking.
    """
    self.orbits = defaultdict(set)
    for xy, element in self.check_points.items():
      self.orbits[xy].add(element.id)


  def _check_rotations(self, debug:int = 0) -> None:
    """Check rotation symmetries of the tiling.

    Args:
      debug (int): verbosity of debugging messages.

    """
    if debug > 0:
      print("Checking rotation symmetries...")
    max_order = 6
    orders = (6, 4, 3, 2)
    for order in (x for x in orders if x <= max_order):
      if self._check_order_x_rotation(order, debug):
        break


  def _check_order_x_rotation(self, order:int, debug:int = 0) -> bool:
    """Check rotation symmetry of specified order.

    The order n symmetry is a 360º/n rotation.

    Args:
      order (int): an integer 2, 3, 4, or 6.
      debug (int): level of detail in debug printout.

    """
    if debug > 1:
      print(f"Checking order {order} rotations...")
    new_isometries = set()
    angle = 2 * np.pi / order
    cos, sin = np.cos(angle), np.sin(angle)
    # form rotation matrix
    m = ((cos, -sin), (sin, cos))
    for centre in self.check_points.values():
      # edges can only be centre of 180º rotations - more checks here are
      # possible based on symmetries of a tile shape or on degree sequence at
      # a vertex, but checking for those would be more work - this one is easy
      if centre.id[0] == "e" and order != 2:
        continue
      found = True
      # a store for the projected basis-vector locations
      mappings = defaultdict(set)
      for pt in self.check_points.values():
        if pt.id == centre.id:
          continue
        px, py = pt.xy[0] - centre.xy[0], pt.xy[1] - centre.xy[1]
        pt_dash = self.reducer(
          (m[0][0] * px + m[0][1] * py + centre.xy[0],
           m[1][0] * px + m[1][1] * py + centre.xy[1]))
        # this might be overkill, but id[0] check rules out when a point from
        # one element type projects to the basis-vector coordinates of another
        if (pt_dash in self.check_points and
            pt.id[0] == self.check_points[pt_dash].id[0] and
            pt.species == self.check_points[pt_dash].species):
          mappings[pt_dash].add((pt.id, self.check_points[pt_dash].id))
        else: # if any element doesn't project to check point -> not a symmetry
          found = False
          if debug > 2:
            if pt_dash in self.check_points:
              print(f"""{centre.id:3} MISMATCH {pt}
             {self.check_points[pt_dash]}""")
            else:
              print(f"{centre.id:3} REDUCED-XY {pt_dash} NOT FOUND for {pt.id}")
          break
      if found: # all points projected, so record mappings in orbits dictionary
        for k, v in mappings.items():
          self.orbits[k] = self.orbits[k].union(*v)
        if debug > 2:
          print(f"FOUND {angle * 180/np.pi:.1f} rotation in {centre.id}")
        new_isometries.add(Isometry("Rotation", angle, centre.xy))
        break # we only need to find one
    self.isometries = self.isometries | new_isometries
    if debug > 1:
      print(f"Symmetries found: {new_isometries}")
    return found


  def _check_reflections(self, debug:int = 0) -> None:
    """Check for reflection symmetries.

    This code closely mirrors (no pun intended) rotation symmetry checking of
    _check_for_rotation_symmetries().

    Args:
      debug (int): verbosity of debugging messages.

    """
    if debug > 0:
      print("Checking Reflection symmetries...")
    for m in self.get_potential_mirror_transforms():
      angle = np.acos(m[0][0]) / 2
      if debug > 1:
        print(f"Checking Reflection angle {np.degrees(angle):.1f}º")
      new_isometries = set()
      for centre in self.check_points.values():
        found = True
        mappings = defaultdict(set)
        for pt in self.check_points.values():
          if pt.id == centre.id:
            continue
          px, py = pt.xy[0] - centre.xy[0], pt.xy[1] - centre.xy[1]
          pt_dash = self.reducer(
            (m[0][0] * px + m[0][1] * py + centre.xy[0],
            m[1][0] * px + m[1][1] * py + centre.xy[1]))
          if (pt_dash in self.check_points and
              pt.id[0] == self.check_points[pt_dash].id[0] and
              self._reflection_match(pt, self.check_points[pt_dash])):
            mappings[pt_dash].add((pt.id, self.check_points[pt_dash].id))
          else:
            found = False
            if debug > 2:
              if pt_dash in self.check_points:
                print(f"{centre.id:3} MISMATCH {pt} {self.check_points[pt_dash]}")
              else:
                print(f"{centre.id:3} REDUCED-XY {pt_dash} NOT FOUND for {pt.id}")
            break
        if found:
          for k, v in mappings.items():
            self.orbits[k] = self.orbits[k].union(*v)
          if debug > 2:
            print(f"FOUND reflection in {centre.id} {np.degrees(angle):.1f}")
          new_isometries.add(Isometry("Reflection", angle, centre.xy))
          break
      self.isometries = self.isometries | new_isometries
      if debug > 1:
        print(f"Symmetries found: {new_isometries}")


  def _reflection_match(self, sp1:CheckPoint, sp2:CheckPoint) -> bool:
    type1, type2 = sp1.id[0], sp2.id[0]
    if type1 != type2:
      return False
    if type1 in "ev":
      return sp1.species[0] == sp2.species[1]
    return sp1.species[0] == sp2.species[1] and sp1.species[2] == sp2.species[2]


  def get_potential_mirror_transforms(self) -> set[float]:
    """Return transformation matrices for reflections parallel/perp to edges.

    Return these as transformation matrices because floating point calculations
    eventually applied are based on these, so rounding done to eliminate
    duplicates is better done here, rather than on angles involved.
    """
    def _reflection_matrix(x):
      """Return transformation matrix for reflection in mirror at angle x."""
      cos, sin = round(np.cos(2 * x), 6), round(np.sin(2 * x), 6)
      return ((cos, sin), (sin, -cos))
    # reflections can only be tiling symmetries if they are in mirror lines
    # that are also mirrors of tiles, or parallel/perpendicular to edges
    t_mirrors = set() # not sure if the tile symmetries are needed
    # t_mirrors = itertools.chain.from_iterable(
    #   [[t.angle for t in Symmetries(t.geometry).get_reflections()]
    #             for t in self.tiles.values()])
    # t_mirrors = {_reflection_matrix(((a + 360) % 180) * np.pi / 180)
    #              for a in t_mirrors}
    e_parallel = [e.get_bearing() for e in self.edges.values()]
    e_perp = [b + 90 for b in e_parallel]
    e_parallel = {_reflection_matrix(((a + 360) % 180) * np.pi / 180)
                  for a in e_parallel}
    e_perp = {_reflection_matrix(((a + 360) % 180) * np.pi / 180)
              for a in e_perp}
    return t_mirrors | e_perp | e_parallel


  def _label_elements(self) -> None:
    """Label elements according to their transitivity class memberships."""
    self._setup_transitivity_classes()
    self._label_vertices()
    self._label_edges()
    self._label_tiles()


  def _setup_transitivity_classes(self) -> None:
    """Build the Topology *_transitivity_classes lists."""
    self.vertex_transitivity_classes = []
    self.edge_transitivity_classes = []
    self.tile_transitivity_classes = []
    # networkx.connected_components() is a convenient way to assemble orbits
    # from sets of ids: each orbit is a connected component of element IDs
    element_sets = nx.connected_components(
      nx.from_edgelist(
        itertools.chain.from_iterable(
          [itertools.combinations_with_replacement(x, 2)
          for x in self.orbits.values()])))
    for elements in element_sets:
      element_type = next(iter(elements))[0]
      if element_type == "v":
        self.vertex_transitivity_classes.append(list(elements))
      elif element_type == "e":
        self.edge_transitivity_classes.append(list(elements))
      else:
        self.tile_transitivity_classes.append(list(elements))


  def _label_vertices(self) -> None:
    for i, orbit in enumerate(self.vertex_transitivity_classes):
      for element_id in orbit:
        self.points[int(element_id[1:])].transitivity_class = LABELS[i]
    # record the vertices that are needed to form the dual
    self.dual_centres = [k for k, v in self.points.items()
                         if v.transitivity_class is not None]
    # then ensure all vertices are assigned a transitivity class
    for v in self.points.values():
      if v.transitivity_class is None:
        matching_cp = self.check_points[self.reducer(v.centre)]
        v.transitivity_class = self.points[
          int(matching_cp.id[1:])].transitivity_class


  def _label_edges(self) -> None:
    for i, orbit in enumerate(self.edge_transitivity_classes):
      for element_id in orbit:
        self.edges[int(element_id[1:])].transitivity_class = labels[i]
    # ensure all edges are assigned a transitivity class
    for e in self.edges.values():
      if e.transitivity_class is None:
        matching_cp = self.check_points[self.reducer(e.centre)]
        e.transitivity_class = self.edges[
          int(matching_cp.id[1:])].transitivity_class


  def _label_tiles(self) -> None:
    for i, orbit in enumerate(self.tile_transitivity_classes):
      for element_id in orbit:
        self.tiles[int(element_id[1:])].transitivity_class = i


  def vertices_in_tiles(self, tiles: dict[Tile]) -> list[Vertex]:
    """Get vertices incident on tiles in supplied list.

    Args:
      tiles (list[Tile]): tiles whose vertices are required.

    Returns:
      list[Vertex]: the required vertices.

    """
    vs = set()
    for tile in tiles.values():
      vs = vs.union(tile.corners)
    return [self.points[v] for v in vs]


  def edges_in_tiles(self, tiles: dict[Tile]) -> list[Edge]:
    """Get edges that are part of the boundary of tiles in supplied list.

    Args:
      tiles (list[Tile]): tiles whose edges are required.

    Returns:
      list[Edge]: the required edges.

    """
    es = set()
    for tile in tiles.values():
      es = es.union(tile.edges)
    return [self.edges[e] for e in es]


  def add_vertex(self, pt: geom.Point) -> Vertex:
    """Add and return Vertex at the specified point location.

    No attempt is made to ensure Vertex IDs are an unbroken sequence: a new ID
    is generated one greater than the existing highest ID. IDs will usually be
    an unbroken sequence up to removals when geometry transformations are
    applied.

    Args:
      pt (geom.Point): point location of the Vertex.

    Returns:
      Vertex: the added Vertex object.

    """
    n = 0 if len(self.points) == 0 else max(self.points.keys()) + 1
    v = Vertex(self, pt, n)
    self.points[n] = v
    return v


  def add_edge(self, vs: list[int]) -> Edge:
    """Create an Edge from the suppled vertices and return it.

    The new Edge is added to the edges dictionary. Edges are self indexing by
    the IDs of their end Vertices.

    Args:
      vs (list[Vertex]): list of Vertices in the Edge to be created.

    Returns:
        Edge: the added Edge.

    """
    e = Edge(self, vs)
    self.edges[e.ID] = e
    self.edges_by_corners[e.corners] = e
    return e


  def _get_vertex_dual_tiles(self) -> None:
    """Set dual tiles of the tiling vertices."""
    tiles = [self.points[v].get_dual_tile() for v in self.dual_centres]
    return [t for t in tiles if t is not None]


  def get_dual_tile_unit(self) -> Tileable:
    """Return dual tileable unit of this topology's tileable.

    Returns:
      Tileable: a Tileable unit representing dual of the Topology's tiling.

    """
    dual_tile_unit = copy.deepcopy(self.tileable)
    dual_tiles = self._get_vertex_dual_tiles()
    dual_tile_unit.tiles = gpd.GeoDataFrame(
      geometry = gpd.GeoSeries(dual_tiles), crs = self.tileable.crs,
      data = {"tile_id": tiling_utils.TILE_IDS[:len(dual_tiles)]})
    dual_tile_unit._reselect_tiles_by_vectors()
    dual_tile_unit._setup_regularised_prototile(override = True)
    return dual_tile_unit


  def transform_geometry(
      self,
      new_topology: bool,
      apply_to_tiles: bool,
      selector: str,
      transform_type: str,
      **kwargs: dict[str:float]) -> Tileable:
    r"""Get a new Topology by applying specified transformation.

    A transformation specified by `transform_type` and keyword arguments is
    applied to elements in the Topology whose labels match the selector
    parameter. The transform is optionally applied to update tiles and
    optionally requests a new Topology object.

    Implemented in this way so that transformations can be applied one at a time
    without creating an intermediate set of new tiles, which may be invalid and
    fail. So, if you wish to apply (say) 3 transforms and generate a new
    Topology leaving the existing one intact:

        new_topo = old_topo.transform_geometry(True,  False, "a", ...) \
                           .transform_geometry(False, False, "B", ...) \
                           .transform_geometry(False, True,  "C", ...)

    The first transform requests a new Topology, subsequent steps do not, and it
    is only the last step which attempts to create the new tile polygons.

    **kwargs supply named parameters for the requested transformation.

    Args:
      new_topology (bool): if True returns a new Topology object, else returns
        the current Topology modified.
      apply_to_tiles (bool): if True attempts to create new Tiles after the
        transformation has been applied. Usually set to False, unless the last
        transformation in a pipeline, to avoid problems of topologically invalid
        tiles at intermediate steps.
      selector (str): label of elements to which to apply the transformation.
        Note that all letters in the supplied string are checked, so you can
        use e.g. "abc" to apply a transformation to edges labelled "a", "b" or
        "c", or "AB" for vertices labelled "A" or "B".
      transform_type (str): name of the type of transformation requested.
        Currently supported are `zigzag_edge`, `rotate_edge`, `scale_edge`,
        `push_vertex`, and `nudge_vertex`. Keyword arguments for each are
        documented in the corresponding methods.
      kwargs: contains any needed arguments of the requested transform_type.

    Returns:
      Topology: if new_topology is True a new Topology based on this one with
        after transformation, if False this Topology is returned after the
        transformation.

    """
    print("CAUTION: new Topology will probably not be correctly labelled. "
          "To build a correct Topology, extract the tileable attribute and "
          "rebuild Topology from that.")
    topo = (copy.deepcopy(self)) if new_topology else self
    transform_args = topo.get_kwargs(getattr(topo, transform_type), **kwargs)
    match transform_type:
      case "zigzag_edge":
        for e in topo.edges.values():
          if e.transitivity_class is not None and e.transitivity_class in selector:
            topo.zigzag_edge(e, **transform_args)
      case "rotate_edge":
        for e in topo.edges.values():
          if e.transitivity_class in selector:
            topo.rotate_edge(e, **transform_args)
      case "scale_edge":
        for e in topo.edges.values():
          if e.transitivity_class in selector:
            topo.scale_edge(e, **transform_args)
      case "push_vertex":
        pushes = {}
        for v in topo.vertices_in_tiles(topo.tiles[:topo.n_tiles]):
          if v.transitivity_class in selector:
            pushes[v.ID] = topo.push_vertex(v, **transform_args)
        for ID, (dx, dy) in pushes.items():
          for v in [v for v in topo.points.values() if v.ID == ID]:
            v.geometry = affine.translate(v.geometry, dx, dy)
      case "nudge_vertex":
         for v in topo.points.values():
          if v.transitivity_class in selector:
            topo.nudge_vertex(v, **transform_args)
    if apply_to_tiles:
      for t in topo.tiles.values():
        t.set_corners_from_edges()
    topo.tileable.tiles.geometry = gpd.GeoSeries(
      [topo.tiles[i].geometry for i in range(topo.n_tiles)])
    topo.tileable._setup_regularised_prototile()
    return topo


  def get_kwargs(self, fn: Callable, **kwargs: dict[str:str | float]) -> dict:
    """Filter the supplied kwargs to only contain arguments required by fn.

    Args:
      fn (Callable): the function that is to be inspected.
      **kwargs (str | float): kwargs to be filtered.

    Returns:
      str | float: filtered dictionary of kwargs.

    """
    args = inspect.signature(fn).parameters
    return {k: kwargs.pop(k) for k in dict(kwargs) if k in args}


  def zigzag_edge(
      self,
      edge: Edge,
      start: str = "A",
      n: int = 2,
      h: float = 0.5,
      smoothness: int = 0,
    ) -> dict[tuple[int]: tuple[int]]:
    """Apply zigzag transformation to supplied Edge.

    Currently this will only work correctly if n is even.

    TODO: make it possible for odd numbers of 'peaks' to work (this may require
    allowing bidirectional Edges, i.e. storing Edges in both directions so that
    all Tile edges are drawn CW). The `start` parameter is a temporary hack for
    this.

    Args:
      edge (Edge): Edge to transform
      start (str, optional): label at one end of edge which is used to determine
        the sense of h, enabling C-curves with an odd number n of zigs and zags
        to be applied. Defaults to 'A'.
      n (int, optional): number of zigs and zags in the edge. Defaults to 2.
      h (float, optional): width of the zig zags relative to edge length.
        Defaults to 0.5.
      smoothness (int, optional): spline smoothness. 0 gives a zig zag proper,
        higher values will produce a sinusoid. Defaults to 0.

    """
    corners = []
    for i, (v0, v1) in enumerate(
        zip(edge.get_corners()[:-1], edge.get_corners()[1:], strict = True)):
      if n % 2 == 1 and v0.transitivity_class != start:
        h = -h
      ls = self.zigzag_between_points(v0.geometry, v1.geometry, n, h, smoothness)
      new_IDs = [self.add_vertex(geom.Point(xy)).ID for xy in ls.coords[1:-1]]
      corners.extend([edge.corners[i], *new_IDs])
    del self.edges_by_corners[edge.corners]
    edge.corners = tuple(c for c in [*corners, edge.corners[-1]])
    self.edges_by_corners[edge.corners] = edge


  def zigzag_between_points(
      self,
      p0: geom.Point,
      p1: geom.Point,
      n: int,
      h: float = 1.0,
      smoothness: int = 0,
    ) -> geom.LineString:
    """Return a zig zag line between two points.

    Args:
      p0 (geom.Point): start point.
      p1 (geom.Point): end point.
      n (int): number of zig zags.
      h (float, optional): amplitude of zig zags relative to distance between
        points. Defaults to 1.0.
      smoothness (int, optional): number of additional points to add. If
        set to 0 a straight line zig zag is produced. Defaults to 0.

    Returns:
      geom.LineString: the resulting zig zag line.

    """
    r = p0.distance(p1)
    xs = np.linspace(0, n * np.pi, 2 + n + (n + 1) * smoothness, endpoint = True)
    ys = [np.sin(x) for x in xs]

    sfx = 1 / max(xs) * r
    sfy = h * r / 2
    theta = np.arctan2(p1.y - p0.y, p1.x - p0.x)

    ls = geom.LineString(
      [geom.Point(x, y) for x, y in zip(xs, ys, strict = True)])
    ls = affine.translate(ls, 0, -(ls.bounds[1] + ls.bounds[3]) / 2)
    ls = affine.scale(ls, xfact = sfx, yfact = sfy, origin = (0, 0))
    ls = affine.rotate(ls, theta, (0, 0), use_radians = True)
    x0, y0 = next(iter(ls.coords))
    return affine.translate(ls, p0.x - x0, p0.y - y0)


  def rotate_edge(
      self,
      edge: Edge,
      centre: str = "",
      angle: float = 0,
    ) -> None:
    """Rotate edge.

    Args:
      edge (Edge): the edge to rotate.
      centre (str): centre of rotation which should be label of one of its
        end point vertices or "" when rotation will be about the Edge centroid.
        Defaults to "".
      angle (float): angle of rotation.

    """
    v0, v1 = edge.get_vertices()
    ls = geom.LineString([v0.geometry, v1.geometry])
    if v0.transitivity_class == centre:
      c = v0.geometry
    elif v1.transitivity_class == centre:
      c = v1.geometry
    else:
      c = ls.centroid
    ls = affine.rotate(ls, angle, origin = c)
    v0.geometry, v1.geometry = [geom.Point(c) for c in ls.coords]


  def scale_edge(self, edge: Edge, sf: float = 1.0) -> None:
    """Scale edge.

    Args:
      edge (Edge): the edge to scale.
      sf (float): amount by which to scale the edge.

    """
    v0, v1 = edge.get_vertices()
    ls = geom.LineString([v0.geometry, v1.geometry])
    ls = affine.scale(ls, xfact = sf, yfact = sf, origin = ls.centroid)
    v0.geometry, v1.geometry = [geom.Point(c) for c in ls.coords]


  def push_vertex(self, vertex: Vertex, push_d:float) -> tuple[float]:
    """Return displacement vector to push a vertex based on incident edges.

    Args:
      vertex (Vertex): the vertex to push.
      push_d (float): the distance to push it.

    """
    neighbours = [self.points[v] for v in vertex.neighbours]
    dists = [vertex.geometry.distance(v.geometry) for v in neighbours]
    x, y = vertex.geometry.x, vertex.geometry.y
    unit_vectors = [((x - v.geometry.x) / d, (y - v.geometry.y) / d)
                    for v, d in zip(neighbours, dists, strict = True)]
    return  (push_d * sum([xy[0] for xy in unit_vectors]),
             push_d * sum([xy[1] for xy in unit_vectors]))


  def nudge_vertex(self, vertex: Vertex, dx: float, dy: float) -> None:
    """Nudge vertex by specified displacement.

    Args:
      vertex (Vertex): the vertext to nudge.
      dx (float): x displacement.
      dy (float): y displacement.

    """
    vertex.geometry = affine.translate(vertex.geometry, dx, dy)


  def _get_tile_geoms(self) -> gpd.GeoDataFrame:
    """Return GeoDataFrame of the tiles.

    Returns:
      gpd.GeoDataFrame: tiles as a GeoDataFrame, with their transitivity class
        and label as attributes.

    """
    return gpd.GeoDataFrame(
      data = {
        "transitivity_class": [t.transitivity_class for t in self.tiles.values()],
        "label": [t.label for t in self.tiles.values()]},
      geometry = gpd.GeoSeries([t.geometry for t in self.tiles.values()]))


  def _get_point_geoms(self) -> gpd.GeoDataFrame:
    """Return tiling vertices and tile corners as a GeoDataFrame of Points.

    Returns:
      gpd.GeoDataFrame: corners and vertices of the tiling, including
        transitivity_class, label, and is_tiling_vertex as attributes.

    """
    return gpd.GeoDataFrame(
      data = {"transitivity_class": [v.transitivity_class
                                    for v in self.points.values()],
              "is_tiling_vertex": [v.is_tiling_vertex
                                  for v in self.points.values()]},
      geometry = gpd.GeoSeries([v.geometry for v in self.points.values()]))


  def _get_vertex_geoms(self) -> gpd.GeoDataFrame:
    """Return tiling vertices (not corners) as a GeoDataFrame of Points.

    Returns:
      gpd.GeoDataFrame: vertices of the tiling, including transitivity_class and
        label as attributes.

    """
    return gpd.GeoDataFrame(
      data = {"transitivity_class": [v.transitivity_class
                                    for v in self.points.values()
                                    if v.is_tiling_vertex]},
      geometry = gpd.GeoSeries([v.geometry for v in self.points.values()
                                if v.is_tiling_vertex]))


  def _get_edge_geoms(self, offset: float = 0.0) -> gpd.GeoDataFrame:
    """Return tiling edges as GeoDataFrame of LineStrings optionally offset.

    Offsetting the edges allows their direction to be seen when visualised.

    Returns:
      gpd.GeoDataFrame: edges of the tiling including transitivity class and label
        as attributes.

    """
    return gpd.GeoDataFrame(
      data = {"transitivity_class": [e.transitivity_class
                                    for e in self.edges.values()]},
      geometry = gpd.GeoSeries([e.geometry.parallel_offset(offset)
                                for e in self.edges.values()]))
