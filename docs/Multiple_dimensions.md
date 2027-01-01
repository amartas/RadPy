---
layout: page
title: Multiple dimensions
nav_order: 7
---

# Multiple dimensions

Supernovae aren't perfectly spherical, so how one looks can depend on your viewing angle.  Let's run a SN Ia in 2D and look at it from a few different angles.  The script is the one from [SN Ia](SN_Ia.html) with a new mesh, so

1. The model has a second axis, the polar angle
2. The mesh is a `Spherical2D`
3. The observer sorts the light by direction

Our model is a remapped version of a double detonation from [Boos et al. 2021](https://doi.org/10.3847/1538-4357/ac07a2).  It starts as a $$0.85\,M_\odot$$ white dwarf with a thin shell of helium around it.  The helium detonates at the north pole (+z), and the burning wraps around the star and sends a shock inward.  The shock converges on the far side of the core and sets off a second detonation there, which unbinds the star.  This leaves us with lopsided ejecta that have $$0.14\,M_\odot$$ of $$^{56}$$Ni, and more than half of it is within 60° of the south pole (-z).

The full script is `examples/SN_Ia_2D/run.py` and the model is `boos_2021_model.h5`.  We use LTE, so it runs in ~$$12\,minutes$$ on an RTX 5090.

## 1. Load a 2D model

```python
with h5py.File(model_path, "r") as file:
    t_start = float(file["time"][()])
    r_borders = file["r_borders"][:]            # (n_r + 1)
    phi_borders = file["phi_borders"][:]        # (n_phi + 1), angle from the +z axis
    Z = file["Z"][:]
    A = file["A"][:]
    density_2d = file["density"][:]             # (n_r, n_phi)
    mass_fraction_2d = file["mass_fraction"][:] # (n_r, n_phi, n_isotopes)
    T_gas_start_2d = file["temperature"][:]     # (n_r, n_phi)

density = density_2d.reshape(-1)
mass_fraction = mass_fraction_2d.reshape(-1, Z.size)
T_gas_start = T_gas_start_2d.reshape(-1)
```

Our model has 90 shells and angles, which makes 8,100 cells.  Each cell is a ring around the z axis since the model looks the same from every azimuth.  There are two things to know before you load your own:

- *`phi` is the polar angle.*  It goes from 0 at the +z axis to π at the -z axis.  The azimuth is `theta`, which we don't need in 2D.  Plenty of textbooks use these the other way around, so check which one your model uses.
- *The cells go in one flat list.*  This is true for every mesh so that the operators don't need to know how many dimensions you have.  In 2D, the cell at `(i_r, i_phi)` is number `i_r * n_phi + i_phi`, which means that the angle changes fastest.  If your arrays have the shape `(n_r, n_phi)`, then `reshape(-1)` gives you this order.  To go back, use something like `mesh.gas.T_gas.reshape(mesh.shape)`.

If your arrays are `(n_phi, n_r)`, transpose them first.  RadPy checks the number of cells, which is the same for both orders, so it'll run a scrambled supernova without complaining.  RadPy also doesn't have a cylindrical mesh (yet).  If your model uses one (ours did), you need to remap it first.

It's a good idea to plot your model before you run it since a scrambled one is usually easy to spot.  You need the corners of the cells, which come straight from the two sets of borders:

```python
velocity_borders = r_borders / t_start / 1.0e8 # [1000 km/s]
v_x = velocity_borders[:, None] * np.sin(phi_borders)
v_z = velocity_borders[:, None] * np.cos(phi_borders)
i_Ni56 = np.flatnonzero((Z == 28) & (A == 56))[0]

figure, axis = plt.subplots(figsize=(7.0, 5.0), layout="compressed")
axis.pcolormesh(-v_x, v_z, density_2d, cmap="Blues", norm=LogNorm(1.0e-15, 2.0e-10))
axis.pcolormesh(v_x, v_z, mass_fraction_2d[:, :, i_Ni56], cmap="Reds", vmin=0.0, vmax=1.0)
```

Both sides of the z axis are the same, so we put the density on the left and the $$^{56}$$Ni on the right.  `examples/SN_Ia_2D/plot_results.py` has the rest of this plot and the other ones on this page.

![Density and nickel mass fraction of the 2D model at 2 days after the explosion](assets/images/snia_2d_model.png)

~70% of the $$^{56}$$Ni is south of the center, so our model is the right way up.

## 2. Build the mesh

```python
mesh = rp.mesh.Spherical2D(r_borders, phi_borders, flow="homologous", t=t_start)
```

This is the same as `Spherical1D` with one more argument.  Our angles go all the way from 0 to π, so the outer edge is the one border that we have.  If yours stop early, for example at the equator, you get a border there too, which reflects by default.

The composition, fields, operators, and loop are the same as in 1D.  There are three smaller changes:

- *We use 10 times more packets:*  Each viewing angle gets about a quarter of the ones that escape and we have 60 times more cells to fill, so we want better signal.
- *The $$^{56}$$Ni needs to decay first:*  The model has the composition from right after the explosion, so we call `decay_composition(mesh, t_start)` before the first `lte(mesh)`.
- *The snapshots have two fields:*  We give `Snapshot` the arguments `groups=()` and `fields=[rp.fields.DENSITY, rp.fields.T_GAS]`.  By default, it also saves every ion fraction in every cell, and with 8,100 cells and 394 steps this adds up to ~$$9\,GB$$ before compression.

When the run starts, RadPy tells you that ~3,400 cells are at the low end of the temperature range.  These are the outermost cells, which are made of thin, unburned helium that absorbs almost nothing.  They make up about 0.02% of the mass, so we don't need to worry about them.

## 3. Attach the observer

```python
sim.Attach("observer", rp.transport.Observer(spectrum, time_binning="log", t_min=t_start,
                                             t_max=t_end, dt_fraction=0.05,
                                             n_phi=4, phi_binning="cos"))
```

`n_phi` is the number of viewing angles.  A packet goes into one of these bins by the direction that it leaves in.  `phi_binning="cos"` gives each bin the same solid angle so that they all get an even share of the packets.  Ours have edges at 0°, 60°, 90°, 120°, and 180°.  The default, `"angle"`, makes bins that are equally wide in `phi`, so the ones at the poles end up small and noisy.

The observer's bins have nothing to do with the cells of the mesh.  You could use 20 viewing angles here and each would have 5 times fewer packets.  In 3D, you can also set `n_theta` to split the light by azimuth.

## 4. Read the observer's output

```python
data = rp.output.ReadSpectrum("spectrum.h5")
with h5py.File("spectrum.h5", "r") as file:
    phi_edges = np.degrees(file["spectrum/phi_edges"][:]) # [degrees]

time = data["time"] / cst.day2s      # [d]
Lnu = data["Lnu_angular"][:, :, 0, :]
```

We used `Lnu` in 1D, which is the average over all directions.  Now we want `Lnu_angular`, which has the axes (time, polar angle, azimuth, frequency).  We have a single azimuth bin, so we drop that axis and get one spectrum for each time and viewing angle.  `ReadSpectrum` doesn't give you the angles, so we get them from the file ourselves.

Each of these is the luminosity that an observer in that direction would *infer* if they assumed that the supernova was the same from every side (isotropic).  It also means that you shouldn't add the viewing angles together.  Their solid angle-weighted average is the true luminosity, and since our bins have equal solid angles, it's just an average.

### Light curves

```python
luminosity = (Lnu * np.diff(data["nu_edges"])).sum(axis=-1) # (n_t, n_phi) [erg/s]
```

![Light curves of the 2D model from four viewing angles](assets/images/snia_2d_light_curves.svg)

From near the south pole, the supernova peaks at $$6.0 \times 10^{42}\,erg\,s^{-1}$$ around day 11.  From near the north pole, it peaks at $$2.5 \times 10^{42}\,erg\,s^{-1}$$ around day 13.  That's a factor of 2.4 from the same explosion.  The $$^{56}$$Ni is closer to the southern surface, so light that heads south has less gas to get through and it gets out earlier.  By day 35, the two poles are within ~16% of each other because the ejecta are thin enough to let light out in every direction.  If you plot the whole run, cut everything after ~$$85\,days$$.  Light from the far side of the ejecta is still on its way to us when the run ends, so those last time bins are too faint.

### Spectra

```python
wavelength = cst.c_light / data["nu"] * 1.0e8           # [Angstrom]
L_lambda = Lnu * data["nu"] ** 2 / cst.c_light * 1.0e-8 # [erg/s/Angstrom]
```

![Spectra of the 2D model from four viewing angles at 12, 20, and 35 days after the explosion](assets/images/snia_2d_spectra.svg)

The extra light from the south is mostly blue.  At $$12\,days$$, ~85% of it is at wavelengths below $$5500\,\AA$$, while the two poles are within ~30% of each other between 5500 and $$10,000\,\AA$$.

Next, look at the dip near $$8000\,\AA$$ in the same panel, which is the Ca II infrared triplet.  From the north, it's deep and its minimum is blueshifted by ~$$19,500\,km/s$$.  From the south, it's shallow and the blueshift is ~$$13,500\,km/s$$.  This comes from the anisotropies since the calcium reaches ~$$20,000\,km/s$$ in the north and ~$$13,000\,km/s$$ in the south.  By $$35\,days$$, the spectra from all directions have the same main features.

## 5. Go to 3D

If your model isn't symmetric about an axis, you need a 3D mesh.  RadPy has two:

- `rp.mesh.Spherical3D(r_borders, phi_borders, theta_borders)` adds the azimuth to what we did here.  The flat list has the azimuth changing fastest, so arrays with the shape `(n_r, n_phi, n_theta)` work with `reshape(-1)` too.
- `rp.mesh.Voronoi3D(cell_centers, box_borders)` builds its cells around any set of points.  You give it an `(n_cells, 3)` array of positions and a `(3, 2)` array with the walls of a box, and each cell is the space that's closest to its point.  Your fields need one row for each point, in the same order.

The Voronoi mesh lets you put your cells where you need them.  A spherical mesh has the same angles in every shell, so its cells get tiny near the center and the poles whether you need them there or not.  With a Voronoi mesh, you can use small cells where the density (or some other quantity) changes quickly and large ones everywhere else.  You choose the points yourself, so this part is up to you.

Here's the same supernova in 3D with 24,000 Voronoi cells.  The left half is the density and the right half is the gas temperature, both in a slice through the center:

![Density and gas temperature in a slice through the 3D Voronoi model at 19.8 days after the explosion](assets/images/snia_3d_voronoi.svg)

Looks cool, huh?  The small cells follow the steep edge of the dense ejecta and the hottest gas is south of the center with the $$^{56}$$Ni.  This run uses NLTE and it took just under $$2\,hours$$ on eight A100 GPUs.  ~80% of that time went into the rate equations.  As a sanity check, its peak luminosity is within 2% of the same NLTE run in 2D from every viewing angle.  If you have more than one GPU, give both expensive operators a list of them:

```python
devices = ["cuda:0", "cuda:1", "cuda:2", "cuda:3"]
nlte = rp.atomic.NLTE(atomic_data, devices=devices)
imc = rp.transport.IMC(n_packets=n_packets, devices=devices)
```

The mesh and everything else stay on the first one.  Start with a small model in LTE and make sure that it works before you do this since a typo is a lot more annoying on eight GPUs than one.
