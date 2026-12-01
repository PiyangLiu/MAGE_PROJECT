# Thermodynamic tangent libraries

Each phase library contains dual coordinates, Massieu potentials and their gradients. A selected model records the retained tangent indices and the smoothing scale of each branch.

Binary and nonisothermal Peng–Robinson libraries combine coexistence states and homogeneous states. The symmetric liquid model supplies conjugate branch compositions, and the hydrogen–brine libraries resolve dilute hydrogen on the aqueous and gas branches. The flow and six-component models sample homogeneous states throughout their operating domains. The embedding calculation selects supports in intrinsic coordinates.

For GERG-2008, homogeneous pressure–composition probes and saturation endpoints place the native tangents. Thermopack supplies the reference equation of state. From the repository directory, run

~~~sh
python -B construction/rebuild_gerg.py gerg_library
~~~

The calculation writes the liquid and vapour libraries and checks their coordinates, potentials, gradients, smoothing scales and shared offset against the [GERG selection input](../libraries/gerg.npz). The [equilibrium calculations](../README.md) use the thermodynamic libraries for all eight cases.
