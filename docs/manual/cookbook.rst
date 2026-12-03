Work with streamlines in Python
===============================

Read a native tractogram
------------------------

The TCK reader returns a memory-mapped array of physical coordinates (RAS, mm)
and an array of separator indices. The owner retains the underlying file for
the lifetime of the mapping. Supplying `expected` checks the payload count.
This example creates synthetic geometry in a temporary directory.

.. code-block:: python

   from pathlib import Path
   from tempfile import TemporaryDirectory
   import numpy as np
   from anatractpy.population.science import save_tck, raw_tck, vertices

   curve = np.array([[1, 2, 3], [4, 6, 3]], dtype=np.float32)
   with TemporaryDirectory() as tmp:
       path = Path(tmp) / "example.tck"
       save_tck(path, [curve])
       points, separators = raw_tck(path, expected=1)
       first = vertices(points, separators, 0).copy()
   assert np.linalg.norm(first[1] - first[0]) == 5

Interpret threshold boundaries
-------------------------------

.. code-block:: python

   from anatractpy.population.bootstrap_common import threshold_count
   from anatractpy.population.products import fa_class

   assert threshold_count(7, 0.75) == 6
   assert fa_class(0.35) == "green"
   assert fa_class(float("nan")) == "white"

The first function returns the minimum number of distinct participants needed
for inclusive support. The second converts a finite, already calculated FA
value into the display class. It does not estimate the value from geometry.

File-based jobs
---------------

Choose a command by the data that you have. `anatractpy_microstructure_subject`
summarizes a subject's supplied FA, MD, RD and AD volumes using projection and
anatomical support. `anatractpy_population_match` consumes prepared participant
geometry and the population master. Each command lists its own file contract in
:doc:`commands`. See :doc:`methods` for how zero support, invalid voxels,
repeated participants and missing metric maps affect interpretation.
