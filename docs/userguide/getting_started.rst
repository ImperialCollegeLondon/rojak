
Getting Started
===================

Background
------------

Aviation turbulence is atmospheric turbulence occurring at length scales large enough (approximately 100m to 1km) to affect an aircraft [Sharman2016]_. According to the National Transport Safety Board (NTSB), turbulence experienced whilst onboard an aircraft was the leading cause of accidents from 2009 to 2018 [NTSB2021]_. Clear air turbulence (CAT) is a form of aviation turbulence which cannot be detected by the onboard weather radar. Thus, pilots are unable to preemptively avoid such regions. In order to mitigate this safety risk, CAT diagnostics are used to forecast turbulent regions such that pilots are able to tactically avoid them.

What in the World Is ``rojak``? What Can I Use It For?
-------------------------------------------------------

``rojak`` is a Python library and command line interface (CLI) tool for analysing aviation turbulence.
Rojak is also salad with Javanese origins. Colloquially (in Malaysia and Singapore), it means a mixture of things.

``rojak``'s features not only allow users to perform operational forecasting of CAT but also to interrogate the intensification in frequency and severity of CAT due to climate change [Williams2017]_ [Storer2017]_ [Kim2023]_, such as by analysing the climatological distribution of the probability of encountering turbulence at different severities (e.g. light turbulence or moderate-or-greater turbulence) for each turbulence diagnostic. These applications involve high-volume datasets, ranging from tens to hundreds of gigabytes, necessitating the use of parallelisation to preserve computational tractability and efficiency, while substantially reducing execution time. As such, ``rojak`` leverages `Dask`_ to process larger-than-memory data and to run in a distributed manner [@pydataDask].

Command Line Interface
------------------------

Once ``rojak`` has been installed, the commands of the CLI tool is displayed via,

.. code-block::

    $ rojak --help

     Usage: rojak [OPTIONS] COMMAND [ARGS]...

    ╭─ Options ────────────────────────────────────────────────────────────────────╮
    │ --install-completion          Install completion for the current shell.      │
    │ --show-completion             Show completion for the current shell, to copy │
    │                               it or customize the installation.              │
    │ --help                        Show this message and exit.                    │
    ╰──────────────────────────────────────────────────────────────────────────────╯
    ╭─ Commands ───────────────────────────────────────────────────────────────────╮
    │ run    Performs analysis on data according to configuration file             │
    │ data   Perform operations on data                                            │
    ╰──────────────────────────────────────────────────────────────────────────────╯

The ``--help`` can be run on the commands (e.g. ``run``) to information about the required arguments.

To install the auto-completions for your shell,

.. code-block::

    $ rojak --install-completion

``rojak`` has several functionalities. As such, each functionality corresponds to a command within the CLI.
Currently, there two main functions,

#. ``run``: Performing the turbulence analysis on data. As there are a multitude of permutations which would involve too many CLI flags, the control flow of the program is dictated by the configuration file. The full set of available settings can be found in the :doc:`configuration </api/generated/rojak.orchestrator.configuration>` API reference
#. ``data``: Command for retrieving and pre-processing turbulence data

Computing Clear Air Turbulence (CAT) diagnostics
-------------------------------------------------

The analysis through the CLI tool is controlled through a yaml configuration file. Below is an example ``yaml`` file.

.. code-block:: yaml

    contrails_config: null
    data_config:
      meteorology_config: null
      spatial_domain:
        maximum_latitude: 90.0
        maximum_longitude: 180.0
        minimum_latitude: -90.0
        minimum_longitude: -180.0
    image_format: png
    name: test
    output_dir: output
    plots_dir: plots
    turbulence_config:
      chunks:
        pressure_level: 3
        latitude: 721
        longitude: 1440
      diagnostics:
        - deformation
        - richardson
        - f3d
        - ubf
        - ti1
        - ngm1
        - nva
        - dutton
        - edr_lunnon
        - brown1
      phases:
        calibration_phases:
          calibration_config:
            calibration_data:
              data_source: era5
              location:
                type: files
                root: <path_to_meteorological_calibration_data>
            diagnostic_distribution_file_path: null
            percentile_thresholds:
              light: 97.0
              light_to_moderate: 99.1
              moderate: 99.6
              moderate_to_severe: 99.8
              severe: 99.9
            thresholds_file_path: null
          phases:
            - thresholds
            - histogram
        evaluation_phases:
          phases:
            - probabilities
            - edr
            - correlation_between_probabilities
            - correlation_between_edr
          evaluation_config:
            evaluation_data:
              data_source: era5
              location:
                type: files
                root: <path_to_meteorological_evaluation_data>

.. code-block::

    $ rojak run <path_to_config_file>.yaml

Running ``rojak`` with the above command and configuration file would,

#. Use data from the entire globe as specified in ``data_config.spatial_domain``
#. Output any plots in ``png`` (``image_format``) into the ``plots/`` directory (``plots_dir``)
#. For the turbulence computations,

   #. Arrays will be chunked according to the dictionary in ``turbulence_config.chunks``. It is important that the chunks are large enough such that derivatives in the 3 spatial dimensions are valid.
   #. The turbulence diagnostics listed under ``turbulence_config.diagnostics`` will be computed, e.g. the Richardson number (``richardson``) and the three-dimensions frontogenesis equation (``f3d``)

#. The turbulence analyses require two set of data - calibration and evaluation. The calibration phase is used to determine the threshold values for determining the turbulence intensity and the distribution of diagnostics to map it to EDR. In the example configuration, ``turbulence_config.phases.calibration_phases.phases`` specifies two phases: thresholds and histogram. Since the threshold phase is specified, the percentiles used to compute the thresholds must be too.
#. The evaluation phases specified will use the output of the calibration phases
#. The meteorological data for each stage is described by ``calibration_data`` and ``evaluation_data`` (see :ref:`met_data_location` below). In this example, every ``*.nc`` file in each directory is loaded.

For more details on what can be specified and the various options for the configuration file, see :py:mod:`rojak.orchestrator.configuration`.

.. _met_data_location:

Specifying Where Meteorological Data Lives
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``calibration_data`` and ``evaluation_data`` are both a :py:class:`rojak.orchestrator.configuration.MeteorologyConfig`, which describes what the data is and where it lives,

* ``data_source``: Which provider the data comes from, and thus how it is read (see :py:class:`rojak.orchestrator.configuration.MetDataSource`). Defaults to ``era5``.
* ``location``: Where the data lives. The ``type`` key selects one of the options below (see :py:mod:`rojak.core.sources`).
* ``engine``: The engine used to read netCDF files (ignored for zarr). Defaults to ``h5netcdf``.
* ``open_kwargs``: Any additional keyword arguments passed to :py:func:`xarray.open_mfdataset` (or :py:func:`xarray.open_zarr` for zarr stores). For example, ``open_kwargs: {join: exact}`` raises an error if the files' coordinates do not line up instead of filling the gaps with ``NaN``.

There are three types of location,

``files`` (:py:class:`rojak.core.sources.FilesLocation`)
    Every file under ``root`` matching ``glob_pattern`` (defaults to ``*.nc``). For example, to load every netCDF file in all the sub-directories,

    .. code-block:: yaml

        location:
          type: files
          root: ~/met_data/era5
          glob_pattern: "**/*.nc"

``template`` (:py:class:`rojak.core.sources.TemplateLocation`)
    Selects files by time rather than by folder layout. Each file name is given by formatting ``template`` with every time step in ``time_window``, stepping by ``frequency`` (a pandas frequency string, defaults to ``1D``). By default, a missing file raises an error. Setting ``on_missing: skip`` skips over them instead. For example, to load the daily files for January 2024,

    .. code-block:: yaml

        location:
          type: template
          root: ~/met_data/era5
          template: "{time:%Y}/{time:%m}/{time:%Y-%m-%d}.nc"
          time_window:
            lower: 2024-01-01T00:00:00Z
            upper: 2024-01-31T00:00:00Z

``zarr`` (:py:class:`rojak.core.sources.ZarrLocation`)
    A single zarr store,

    .. code-block:: yaml

        location:
          type: zarr
          store: s3://my-bucket/era5.zarr
          storage_options:
            anon: true

The ``root`` and ``store`` can be a local path or an `fsspec <https://filesystem-spec.readthedocs.io/>`__ URL (e.g. ``s3://``, ``gs://``, ``https://``). Remote data requires the corresponding fsspec implementation to be installed (e.g. ``s3fs`` for ``s3://``), and any credentials or other options can be provided through ``storage_options``. Remote netCDF files can only be read with the ``h5netcdf`` engine.

.. note::

    Configuration files from earlier versions of ``rojak`` which use ``calibration_data_dir`` and ``evaluation_data_dir`` are still accepted. They are equivalent to a ``files`` location with that directory as the ``root`` and the ``netcdf4`` engine.

Retrieving Data
-------------------------------------------------

``rojak``'s ``data`` command in the CLI tool allows one to perform operations on data,

.. code-block::

    $ rojak data --help

     Usage: rojak data [OPTIONS] COMMAND [ARGS]...

     Retrieve, preprocess, and manage the input data used by rojak analyses

    ╭─ Options ──────────────────────────────────────────────────────────────────────────────────╮
    │ --help          Show this message and exit.                                                │
    ╰────────────────────────────────────────────────────────────────────────────────────────────╯
    ╭─ Commands ─────────────────────────────────────────────────────────────────────────────────╮
    │ amdar        Download and preprocess AMDAR (Aircraft Meteorological Data Relay) turbulence │
    │              observations. Currently supports MADIS                                        │
    │ iata         Preprocess IATA Turbulence Aware aircraft-based automated turbulence reports  │
    │ meteorology  Download meteorological reanalysis data (currently: ECMWF ERA5) used to       │
    │              compute turbulence diagnostics                                                │
    │ utils        Miscellaneous utilities for working with data files                           │
    ╰────────────────────────────────────────────────────────────────────────────────────────────╯

The operations that can be performed are split by the type of data: aircraft turbulence observations (AMDAR data and
IATA Turbulence Aware reports) or meteorological data.

AMDAR Data
^^^^^^^^^^^^^^^^^

``rojak`` has two commands for AMDAR data: ``retrieve`` and ``preprocess``. The ``retrieve`` command gets the data from a public server. As `UKMO MetDB AMDAR data <https://catalogue.ceda.ac.uk/uuid/33f44351f9ceb09c495b8cef74860726>`__ is not publicly available, it is not currently supported.

``rojak`` retrieves `AMDAR data from the NOAA MADIS distribution service <https://amdar.ncep.noaa.gov/index.shtml>`__. Currently, it only supports retrieving data from the `public ftp server <https://madis-data.ncep.noaa.gov/index.shtml>`__.

Running the ``--help`` with the command shows the possible arguments,

.. code-block::

    $ rojak data amdar retrieve --help

For example, if you would like to download all the data in 2024 and place them in the ``~/noaa_amdar`` folder, the command would be,

.. code-block::

    $ rojak data amdar retrieve -s madis -y 2024 -m -1 -d -1 -o ~/noaa_amdar

This allows the user to specify what date range the data should be retrieved. For ``rojak`` to use ACARS AMDAR data in its turbulence analysis, it must first be preprocessed and converted to `parquet <https://parquet.apache.org/>`__ files. To preprocess the data retrieved in the previous step, the command would be,

.. code-block::

    $ rojak data amdar preprocess -s madis -i ~/noaa_amdar -o ~/processed_noaa_amdar

To use this processed AMDAR data in the turbulence analysis, the :py:class:`rojak.orchestrator.configuration.AmdarConfig` to the :py:class:`rojak.orchestrator.configuration.DataConfig` in the configuration file. For example,

.. code-block:: yaml

    data_config:
      spatial_domain:
        maximum_latitude: 90.0
        maximum_longitude: 180.0
        minimum_latitude: -90.0
        minimum_longitude: -180.0
      amdar_config:
        data_dir: "~/processed_noaa_amdar/"
        glob_pattern: "**/*.parquet"
        data_source: madis
        time_window:
          lower: "2024-01-01"
          upper: "2024-12-12T18:00"

IATA Turbulence Aware Data
^^^^^^^^^^^^^^^^^^^^^^^^^^

IATA Turbulence Aware provides aircraft-based automated turbulence reports. ``rojak`` does not download these
reports; its ``iata preprocess`` command converts raw Turbulence Aware CSV files that you already have into
`parquet <https://parquet.apache.org/>`__ files. Running ``--help`` with the command shows the possible arguments:

.. code-block::

    $ rojak data iata preprocess --help

Each row of the output is one report, with the columns ``time`` (the observation time in UTC, without a timezone),
``altitude`` (in feet), ``latitude``, ``longitude``, ``peak`` and ``mean``. A report with a missing or non-finite
latitude, longitude, altitude or time is dropped, so the output can have fewer rows than the input. For example, to preprocess every CSV file in
the ``~/iata_raw`` folder into the ``~/processed_iata`` folder, the command would be,

.. code-block::

    $ rojak data iata preprocess -i ~/iata_raw -g "*.csv" -o ~/processed_iata

``-i`` is either a directory or a single CSV file. If it is a directory, ``-g`` is required: it is a glob pattern,
relative to ``-i``, that selects the files to preprocess. If it is a single file, omit ``-g``. If ``-o`` is omitted, the
output is written into the input directory or, when ``-i`` is a single file, into the directory that contains it.

All the input files are combined into one parquet dataset, a folder of parquet files, inside the output directory. Without
clustering it is named ``unclustered-iata-data.parquet``. With clustering it is named after the clustering parameters,
for example ``clustered-n_3-50_km-10_mins-1000_ft-peak_0_20.parquet``, so that runs with different parameters sit side
by side. The distance, time and altitude in the name are rounded to whole numbers and the threshold to two decimals, and
``no_alt`` replaces the altitude part when altitude is ignored. Running again with parameters that give the same name
replaces the earlier output.

Adding ``--cluster`` groups the reports that are close together in space, time and, optionally, altitude into clusters.
Only reports whose condition value is strictly greater than the threshold (``>``) are clustered. ``--condition-column``
selects which value is compared, ``peak`` or ``mean``, and ``--condition-threshold`` gives the threshold. The other
reports are not clustered.

When ``--cluster`` is given, ``--n-points``, ``--max-separation-km``, ``--max-minutes``, ``--condition-column`` and
``--condition-threshold`` are all required. ``--max-separation-km`` and ``--max-minutes`` set how far apart in space and
time two reports can be and still count as neighbours. ``--n-points`` is the number of neighbours, the report itself
included, that a report needs to start a cluster. ``--max-altitude-delta-ft`` (in feet) optionally limits the altitude
difference between neighbours; if it is omitted, altitude is ignored. None of these options may be given without
``--cluster``. For example,

.. code-block::

    $ rojak data iata preprocess -i ~/iata_raw -g "*.csv" -o ~/processed_iata \
        --cluster --n-points 3 --max-separation-km 50 --max-minutes 10 \
        --condition-column peak --condition-threshold 0.2 --max-altitude-delta-ft 1000

Clustering adds two columns to the output: ``cluster``, the id of the cluster each report belongs to, and
``in_cluster``, which is true for a report in a cluster. ``cluster`` is -1 for a report that is not in a cluster, which
includes every report whose condition value is not above the threshold. Clustering holds all the qualifying reports in
memory at once, so it needs enough memory for them.

The same preprocessing is available from Python through
:py:class:`~rojak.datalib.iata.turbulence_aware.IataObsPreprocessor`, which takes the clustering parameters as a
:py:class:`~rojak.datalib.iata.turbulence_aware.ClusteringConfig`. The following is the clustering example above, written
in Python. Leave out ``clustering`` to skip clustering. Writing parquet needs ``pyarrow``, which the ``amdar`` and
``cli`` extras install.

.. code-block:: python

    from pathlib import Path

    from rojak.datalib.iata import ClusteringConfig, ConditionColumn, IataObsPreprocessor

    preprocessor = IataObsPreprocessor(
        Path("~/iata_raw").expanduser(),
        glob_pattern="*.csv",
        clustering=ClusteringConfig(
            n_points=3,
            max_separation_km=50,
            max_minutes=10,
            condition_column=ConditionColumn.PEAK,
            condition_threshold=0.2,
            max_altitude_delta_ft=1000,
        ),
    )
    preprocessor.apply_preprocessor(Path("~/processed_iata").expanduser())

.. _met_data:

Meteorological Data: ERA5
^^^^^^^^^^^^^^^^^^^^^^^^^^

``rojak`` uses the `Climate Data Store (CDS) <https://cds.climate.copernicus.eu/>`__'s API to retrieve the ERA5 data. To use the functionality, you will need to follow the `CDS instructions on setup to use the API <https://cds.climate.copernicus.eu/how-to-api>`__. The optional dependency in the ``ecmwf`` group must be installed.

Once everything has been setup, you could, for example, download all the data for 2024 on pressure levels for CAT diagnostics using,

.. code-block::

    $ rojak data meteorology retrieve -s era5 -y 2024 -m -1 -d -1 --data-set-name "pressure-level" --default-name cat

.. _Dask: https://docs.dask.org/en/stable/
