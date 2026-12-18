Compositing About Extrema
=========================

This guide shows how to study the field, and the turbulence observations, around a kind of weather feature, such as
low pressure systems. There are three steps:

1. Find the extrema (e.g. lows) in a field with :func:`~rojak.atmosphere.regions.identify_circular_extrema`.
2. Re-project a field about each extremum onto a common grid in km with
   :func:`~rojak.atmosphere.compositing.composite_about_extrema`, and average.
3. Count observations on the grid of the field with :func:`~rojak.core.gridding.grid_observations`, and sum the
   counts about every extremum with :func:`~rojak.atmosphere.compositing.sum_counts_about_extrema`.

Every step is lazy, built on :doc:`dask:array`. Nothing large is computed until you call ``.compute()``.

The examples use the mean sea level pressure (MSLP) file in the repository's test data, ``tests/_static/test_mslp.nc``:
8 time steps over the North Atlantic on a 0.25 degree grid.

Finding the extrema
-------------------

:func:`~rojak.atmosphere.regions.identify_circular_extrema` finds the local minima or maxima of a
``(time, latitude, longitude)`` field. A point is an extremum when it is the smallest (or largest) value within a
circle of ``footprint_radius`` grid points. ``extrema_threshold_value`` keeps only the extrema below (for minima) or
above (for maxima) it.

.. code-block:: python

    import xarray as xr

    from rojak.atmosphere.regions import ExtremaKind, identify_circular_extrema

    mslp = xr.open_dataset("tests/_static/test_mslp.nc", engine="h5netcdf")["msl"]

    # Lows deeper than 1000 hPa
    lows = identify_circular_extrema(mslp, ExtremaKind.MINIMA, extrema_threshold_value=100000)

    lows["local_extrema"].sum(["latitude", "longitude"]).values
    # array([4, 3, 3, 3, 2, 3, 2, 2]) - 22 lows over the 8 time steps

The result is an :class:`xarray.Dataset` on the grid of the input with three variables:

- ``local_extrema``: ``True`` at the centre of each extremum.
- ``extrema_regions``: ``True`` in the region of any extremum that passes the threshold. It is the union of the regions
  of all the extrema in a time step.
- ``extrema_filtered``: the output of the min (or max) filter. The region of one extremum is where it equals its value
  at that extremum's centre, so it tells apart the regions of extrema in the same time step.

Pass this Dataset as it is to the compositing functions below.

Compositing a field
-------------------

:func:`~rojak.atmosphere.compositing.composite_about_extrema` takes each extremum in turn and re-projects its time step
of the target field onto a square grid in km centred on the extremum. It uses an orthographic projection about the
centre, so every composite has the same shape and distances whatever the latitude.

.. code-block:: python

    from rojak.atmosphere.compositing import CompositeInterpolation, composite_about_extrema

    composites = composite_about_extrema(
        mslp,
        lows,
        max_km_extent=2000,  # the grid spans -2000 km to 2000 km in x and y
        grid_km_spacing=25,
        interpolation=CompositeInterpolation.BILINEAR,
    )
    # dims (n_extrema: 22, y_km: 161, x_km: 161), with the time of each extremum on n_extrema

    mean_low = composites.mean("n_extrema").compute()

The extrema are in time order and, within a time step, in row-major order (by latitude index, then longitude index).
The ``time`` coordinate on ``n_extrema`` gives the time step of each one, so you can group or select them, e.g. by
season.

Options:

- ``interpolation``: :attr:`~rojak.atmosphere.compositing.CompositeInterpolation.GRIDDATA` (the default) triangulates
  the projected grid points about every extremum. :attr:`~rojak.atmosphere.compositing.CompositeInterpolation.BILINEAR`
  interpolates bilinearly in latitude and longitude, and is much faster. Points of the km grid that fall off the data's
  domain are ``NaN``.
- ``is_only_extrema_region=True``: each extremum is composited over its own region only. The field is set to ``NaN``
  wherever ``extrema_filtered`` differs from its value at the extremum's centre, so a neighbouring low within the km
  grid does not appear in the composite. Two extrema with equal filtered values share one region.
- ``vert_dim_name``: the name of a vertical dimension of the target. Every level is re-projected about the same centre,
  so the levels share one projection. The extrema themselves have no vertical dimension.
- An :class:`xarray.Dataset` target composites all its variables about the same centres, and gives back a Dataset.

.. code-block:: python

    era5 = xr.open_dataset("era5_pressure_levels.nc", chunks={"time": 4})  # your own data
    composites = composite_about_extrema(
        era5[["temperature", "u_component_of_wind", "v_component_of_wind"]],
        lows,
        vert_dim_name="pressure_level",
        is_only_extrema_region=True,
    )
    # Dataset, each variable with dims (n_extrema, pressure_level, y_km, x_km)

The target and the extrema must be on the same latitude and longitude grid, every time step of the extrema must be in
the target, and the target must not have duplicate times. Otherwise a :class:`ValueError` is raised.

.. note::

    When the composite is built, the number of extrema in each time step is computed, as it sets the length of
    ``n_extrema``. Nothing else is computed until you ask for the result. If the extrema are expensive to compute,
    :meth:`~xarray.Dataset.persist` them first, as they are otherwise computed again with the composite.

    One dask task composites each time chunk of the target, and time steps with no extrema are never read. Chunk the
    target in time only: latitude, longitude and the vertical dimension are rechunked to one chunk each.

Counting observations on the grid
---------------------------------

:func:`~rojak.core.gridding.grid_observations` counts observations, held in a :class:`dask.dataframe.DataFrame` with one
row per observation, at the nearest grid point of a template field. The template's values are never read, only its
coordinates and chunks, so the field the extrema were found in works.

Events are observations with a value above a threshold. Any object with a ``column`` and a ``threshold`` attribute
describes one (see :class:`~rojak.core.gridding.EventCondition`), and each gives a variable named
``n_<column>_gt_<threshold>``.

.. code-block:: python

    import dataclasses

    import dask.dataframe as dd

    from rojak.core.gridding import grid_observations


    @dataclasses.dataclass(frozen=True)
    class Exceeds:
        column: str
        threshold: float


    observations = dd.read_parquet("amdar/")  # your own observations
    counts = grid_observations(observations, mslp, events=[Exceeds("edr", 0.22)])
    # Dataset with n_obs and n_edr_gt_0.22 on (time, latitude, longitude), and the scalar n_unlocated

By default the columns are ``datetime``, ``latitude`` and ``longitude``. Pass ``level_column`` and ``level_dim`` to
count by level too. Each observation goes to its nearest time step, and a tie goes to the larger coordinate. Rows that
cannot be placed (missing coordinates, off the grid, or further than ``time_tolerance`` from every time step) are not
clamped into an edge cell: they are counted in ``n_unlocated``. ``time_tolerance`` defaults to the median time step of
the template. On a global grid the longitude wraps, so either longitude convention works.

Compositing the counts
----------------------

:func:`~rojak.atmosphere.compositing.sum_counts_about_extrema` composites the counts about every extremum and
sums them over the extrema.

.. code-block:: python

    from rojak.atmosphere.compositing import N_CENTRES, sum_counts_about_extrema
    from rojak.core.gridding import N_OBS

    summed = sum_counts_about_extrema(counts, lows, max_km_extent=2000, grid_km_spacing=25).compute()
    # Dataset on (y_km, x_km) with n_obs, n_edr_gt_0.22 and n_centres

    rate = summed["n_edr_gt_0.22"] / summed[N_OBS]  # NaN where there were no observations
    centres = summed[N_CENTRES]  # the number of lows covering each km point

Things to know when reading the result:

- The interpolation does not conserve totals, so the sums are densities (observations per grid cell), not whole
  counts. Ratios of them, such as the event rate above, are what to compare.
- ``n_centres`` is the number of extrema with data at each km point. Points far from the centre, near the edge of the
  data's domain, are covered by fewer extrema. A point with no observations still counts, as zero observations is data.
- The default interpolation for counts is bilinear. The settings are kept in the attributes of the result
  (``max_km_extent``, ``grid_km_spacing``, ``interpolation``, ``is_only_extrema_region``). Build every sum you want to
  compare, e.g. lows and a control set, with the same settings.
- With ``is_only_extrema_region=True``, the counts of each extremum are taken over its own region only, and NaN spreads
  about one grid cell in from the region's edge with bilinear interpolation.

To sum several sets of counts about the same extrema, see :ref:`compositing-several-fields`.

To look at the counts about each extremum on their own, pass ``counts`` to
:func:`~rojak.atmosphere.compositing.composite_about_extrema` instead.

.. _compositing-several-fields:

Compositing several fields about the same extrema
-------------------------------------------------

:func:`~rojak.atmosphere.compositing.composite_about_extrema` and
:func:`~rojak.atmosphere.compositing.sum_counts_about_extrema` each find the extrema again, every time they are called.
To composite several fields about the same extrema, or to sum several sets of counts, build an
:class:`~rojak.atmosphere.compositing.ExtremaCompositor` once with
:meth:`~rojak.atmosphere.compositing.ExtremaCompositor.from_extrema`, then call it on each field. Each call returns a
lazy composite with the same shape and dimensions as :func:`~rojak.atmosphere.compositing.composite_about_extrema`.

Using ``mslp`` and ``lows`` from above:

.. code-block:: python

    from rojak.atmosphere.compositing import CompositeInterpolation, ExtremaCompositor

    compositor = ExtremaCompositor.from_extrema(
        lows,
        interpolation=CompositeInterpolation.BILINEAR,
        max_km_extent=2000,
        grid_km_spacing=25,
    )

    mean_low = compositor(mslp).mean("n_extrema").compute()
    mean_anomaly = compositor(mslp - mslp.mean("time")).mean("n_extrema").compute()

    summed = compositor.sum_counts(counts).compute()  # the counts from the section above

The compositor takes the same ``time_dim_name``, ``lat_dim_name``, ``lon_dim_name``, ``max_km_extent``,
``grid_km_spacing`` and ``is_only_extrema_region`` as :func:`~rojak.atmosphere.compositing.composite_about_extrema`.
Use ``vert_dim_name`` on each call, as the levels belong to the field, not to the extrema.

Where the time goes
^^^^^^^^^^^^^^^^^^^

Building the compositor counts the extrema and records where they are. This is the one computation that the composites
need eagerly, as the length of the output depends on it. The table counts, for ``N`` fields that are dask-backed and not
persisted, how many times each of the two costs is paid:

.. list-table:: Computations for ``N`` fields composited about ``lows``
   :header-rows: 1
   :widths: 40 20 20 20

   * - How the fields are composited
     - Eager computes while building graphs
     - Computes of ``lows`` without region masking
     - Computes of ``lows`` with region masking
   * - :func:`~rojak.atmosphere.compositing.composite_about_extrema` once per field
     - N
     - 0
     - N
   * - One compositor, each composite computed on its own
     - 1
     - 0
     - N
   * - One compositor, composites computed with ``dask.compute(a, b, ...)``
     - 1
     - 0
     - 1
   * - One compositor, ``lows`` persisted first
     - Reads from memory
     - 0
     - Reads from memory

Without region masking, the composites do not depend on ``lows`` once the compositor is built, so they can be computed
in any order and ``lows`` is never computed again. With ``is_only_extrema_region=True``, each composite still needs
``lows["extrema_filtered"]`` for its time steps, so each one computed on its own computes ``lows`` again. Computing the
composites together shares those tasks, and persisting ``lows`` first avoids the repeat when identifying the extrema is
expensive.

.. code-block:: python

    import dask

    lows = lows.persist()  # only if identifying the extrema is expensive

    masked = ExtremaCompositor.from_extrema(
        lows,
        interpolation=CompositeInterpolation.BILINEAR,
        is_only_extrema_region=True,
    )
    mean_low, mean_anomaly = dask.compute(
        masked(mslp).mean("n_extrema"),
        masked(mslp - mslp.mean("time")).mean("n_extrema"),
    )

Compositing about a subset of the time steps
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Counts are sometimes on fewer time steps than the extrema, or shifted in time from them.
:meth:`~rojak.atmosphere.compositing.ExtremaCompositor.for_times` returns a compositor with only the extrema at the time
steps given, so one compositor can serve each set of counts. It does not compute the extrema. It reads the values of
``times`` into memory, a small array of labels, and nothing else is computed.

.. code-block:: python

    compositor = ExtremaCompositor.from_extrema(
        lows,
        interpolation=CompositeInterpolation.BILINEAR,
        max_km_extent=2000,
        grid_km_spacing=25,
    )

    # Counts whose time coordinate is shifted backwards in time
    sums_shifted_backwards = compositor.for_times(counts_shifted_backwards.time).sum_counts(counts_shifted_backwards)
    # Counts whose time coordinate is shifted forwards in time
    sums_shifted_forwards = compositor.for_times(counts_shifted_forwards.time).sum_counts(counts_shifted_forwards)

    summed_backwards = sums_shifted_backwards.compute()

Here ``compositor`` is the one built above. Narrow the compositor, not the extrema: ``lows`` is a Dataset on this page,
so ``lows.for_times`` does not exist. The narrowed compositor keeps the settings of the one it is called on, and that
compositor is not changed.

Times the compositor does not have are ignored, unlike with ``.sel``. This includes times with no extrema, which were
dropped when the compositor was built. So time steps in the counts that have no extrema add nothing.

If none of the time steps with extrema is in the times given,
:meth:`~rojak.atmosphere.compositing.ExtremaCompositor.for_times` raises a :class:`ValueError`. A loop over time
windows, some of which may hold no extrema, must catch it. A times array of the wrong dtype also makes ``for_times``
raise :class:`ValueError`, so check the dtype once before the loop. The ``try`` then wraps the ``for_times`` call alone,
and its ``except`` means only that there are no extrema in this window:

.. code-block:: python

    # Checked once, before the loop, so the except below only catches "no extrema in this window"
    if counts.time.dtype.kind != compositor.step_times.dtype.kind:
        raise ValueError(
            f"Expected counts.time of kind {compositor.step_times.dtype.kind}, got {counts.time.dtype}"
        )

    sums = []
    for window_times in windows:  # time labels of each window, taken from counts.time
        try:
            narrowed = compositor.for_times(window_times)
        except ValueError:  # no time step with extrema in this window
            continue
        sums.append(narrowed.sum_counts(counts.sel(time=window_times)))

Narrowing does not find the extrema again. It reads the values of each ``window_times`` into memory, which is small, but
the extrema are found only once, when the compositor is built, however many windows there are.

Choosing the settings
^^^^^^^^^^^^^^^^^^^^^

``interpolation`` has no default. :func:`~rojak.atmosphere.compositing.composite_about_extrema` defaults to
:attr:`~rojak.atmosphere.compositing.CompositeInterpolation.GRIDDATA`, and
:func:`~rojak.atmosphere.compositing.sum_counts_about_extrema` to
:attr:`~rojak.atmosphere.compositing.CompositeInterpolation.BILINEAR`. Naming it on the compositor means every composite
and sum built from it uses the same one, and no default is picked for you by accident.

``max_km_extent`` must be a whole multiple of ``grid_km_spacing``, so that the grid is symmetric and contains 0 km. Both
must be finite and positive. Otherwise :meth:`~rojak.atmosphere.compositing.ExtremaCompositor.from_extrema` raises a
:class:`ValueError` that gives the nearest valid ``max_km_extent``. For example, with ``grid_km_spacing=30``,
``max_km_extent=2000`` is rejected and ``2010`` is suggested.

Comparing sums from different compositors
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Sums from one compositor are composited the same way, so they can be compared directly. Sums from two compositors, for
example with different ``max_km_extent``, are on different km grids. Plain arithmetic between them uses xarray's default
inner join, which silently trims both to the km points they share. Align them with ``join="exact"`` first, so that a
mismatch raises an error:

.. code-block:: python

    a, b = xr.align(summed_a, summed_b, join="exact")
    rate_a = a["n_edr_gt_0.22"] / a["n_obs"]
    rate_b = b["n_edr_gt_0.22"] / b["n_obs"]

Alignment checks the km grid only. Two sums on the same grid but with different ``interpolation`` or
``is_only_extrema_region`` still align. Check the attributes ``max_km_extent``, ``grid_km_spacing``, ``interpolation``
and ``is_only_extrema_region`` as well, as the sums record the settings they were built with.
