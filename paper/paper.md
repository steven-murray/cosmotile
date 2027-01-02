---
title: 'cosmotile: Differentiable lightcones from periodic cosmological simulations'
tags:
  - Python
  - astronomy
  - cosmology
  - 21 cm
  - reionization
  - simulations
  - lightcones
authors:
  - name: Steven G. Murray
    orcid: 0000-0003-3059-3823
    affiliation: 1
  - name: Paul La Plante
    orcid: 0000-0002-4693-0102
    affiliation: 2
  - name: Nithyanandan Thyagarajan
    orcid: 0000-0003-1602-7868
    affiliation: 3
  - name: Piyanat Kittiwisit
    orcid: 0000-0003-2410-1424
    affiliation: 4, 5
affiliations:
  - name: Stellenbosch University, Stellenbosch, South Africa
    index: 1
  - name: University of Nevada, Las Vegas, Nevada, USA
    index: 2
  - name: CSIRO, Space and Astronomy, Perth, Australia
    index: 3
  - name: University of the Western Cape, Cape Town, South Africa
    index: 4
  - name: South African Radio Astronomy Observatory, Cape Town, South Africa
    index: 5
date: TODO
bibliography: paper.bib
---

# Summary

Astrophysical and cosmological inference from large-scale observations such as
galaxy surveys and line-intensity maps, including high-redshift 21cm intensity maps,
requires forward-models of the observations.
At the core of such models are typically cosmological simulators that produce
snapshot (coeval, comoving) periodic cubes of a given observable quantity.
However, observations form a *lightcone* in which each successive line-of-sight slice
traces both distance and cosmic time. This impacts the line-of-sight structure and must
be included in forward-models for accurate interpretation [@Datta2012].
`cosmotile` implements a simple algorithm to
convert a series of evolving coeval periodic snapshots, in the form of regular grids,
into a past lightcone of arbitrary angular shape.
It is simulation-agnostic, able to post-process outputs from any grid-based simulation
code (and is already incorporated into recent versions of
`21cmFAST` [@Mesinger2011; @Murray2020; @Davies2025]). Furthermore, it includes an
optional auto-differentiable JAX API so that the conversion to observational
coordinates can sit inside gradient-dependent inference pipelines, and benefit from easy
GPU acceleration.

A summary list of features of `cosmotile` is as follows:

* Format-agnostic input and output (works with `numpy` arrays [@Harris2020] rather
  than relying on specific file formats).
* Highly efficient interpolation from the 3D boxes to the 2D shells.
* Support for efficient lightconing over multiple fields with the same geometry.
* Both CPU and GPU APIs (via `scipy`, `numba` and `jax`).
* Auto-differentiation through `jax`.
* Support for creating lightcones of vector quantities, including projection of the
  vector onto the radial coordinate (e.g. creating a line-of-sight velocity field
  from an input 3D velocity field).
* Functions for perturbing lightcone shells due to redshift-space distortions.
* Rigorous tests and benchmarks, including a `theory` module that helps in predicting
  the statistics of the shell from those of the 3D inputs. High-level tests include
  obtaining expected angular power spectra on the shell (as well as expected
  correlations between sightline-pairs on the shell), given input 3D power spectra.


# Statement of need

`cosmotile` aims to solve a single important step in the production of mock observations
for pipeline validation and inference in cosmology: the conversion of coeval grid-based
simulations at a series of cosmic times (redshifts) into a continuous observable
lightcone. It was originally developed in the context of 21cm cosmology, in which
simulators such as `21cmFAST`, `SimFast21` [@Santos2010], and `zreion` [@Battaglia2013]
typically produce 3D fields of various quantities like the 21cm brightness temperature
and neutral hydrogen fraction. Nevertheless, the interface of `cosmotile` is rather
generic, and can work just as well to produce any curved-sky observable out of a
periodic box (e.g. tSZ/kSZ maps, arbitrary line-intensity maps or weak-lensing shells).

# State of the Field

Related packages tend to fall into one of a few categories.
Firstly, simulation codes often include a bespoke lightcone-maker.
These often come with limitations; for example the built-in lightcone routine of
`21cmFAST` (up to v3) relied on a flat-sky approximation.
Beyond this, the code to perform the lightcone conversion in these cases is typically
entangled with the simulation machinery itself and not easily reusable.
Secondly, the essential algorithm behind `cosmotile` has been implemented previously,
but on an ad-hoc basis in support of particular research goals [e.g., @AstroUtils3;
@Kittiwisit2018] rather than as reusable, packaged, tested tools.
Thirdly, there exist packages that directly generate
statistical simulations on a lightcone [e.g. `CoLoRe`, @Ramirez-Perez2022].
These do not support conversion of outputs of existing (coeval) simulators.
Fourthly, tools for generating lightcones from gridded simulations under a *flat-sky
approximation* are often embedded in larger simulation frameworks or toolsets
[e.g. `tools21cm`, @giri2020tools21cm].
Finally, there are lightcone generators that support *discrete* particle simulations
[e.g. `LightGen`, @Shreeram2025], rather than the grid-based fields that `cosmotile`
tackles.

With several semi-numerical simulators available in the space of 21cm cosmology and
line intensity mapping, all of which have similar output data structures (a series of regular 3D grids over redshift), the utility of a standalone package dedicated to
efficiently converting these simulations into observational coordinates is clear.
None of the above existing categories lends itself to iterative contribution towards
this goal (either they are misaligned, dormant, or large compmlex projects with other
primary goals), which motivated building `cosmotile` from scratch.


# Software Design

The basic methodology of `cosmotile` is to utilise the periodic nature of the input
coeval simulation, tiling it in 3D such that it covers a requested 2D spherical
shell, and then interpolating the 3D coordinates onto the requested angular coordinates
on the shell [see Fig. A1 from @Kittiwisit2018].

Our goal is for `cosmotile` to be a focused, fast utility that can easily be applied
across existing grid-based simulations, in support of virtually any observable. This motivated a few architectural decisions.

Firstly, the inputs and outputs are simply `numpy` arrays. The inputs are 3D arrays:
no filetypes or metadata required. All grid-based simulations can be expressed in this
way. The output "observables" are requested at an unstructured set of angular coordinates. No special format is assumed [e.g. `HEALPix`, @Gorski2005] because any such format is representable as unstructured coordinates.

Secondly, given that a typical use case would be to perform the box-to-shell
transformation that `cosmotile` provides *many* times in a given application,
potentially within some larger application-specific loop, we allow for the creation
of pre-processed *interpolators* which can be re-used dynamically. This pattern is
implemented in `21cmFAST v4` [@Davies2025].

Thirdly, to leverage the rapid growth of GPU acceleration without losing the simplicity
of the API design, we implement two interchangeable APIs: one based on `numpy`
(utlising `scipy` and optionally `numba` in its kernels) and another based on `JAX`
[@Jax2018], which can be used either on the CPU or GPU and is auto-differentiable.
With this, differentiable simulators (e.g. simulators written in JAX, or 3D field
emulators) can be combined with `cosmotile` to produce fully differentiable
observational forward models. To our knowledge, this is the first package to offer this
functionality.

Fourthly, we are careful, and flexible, about window functions: for example whether the inputs or outputs are interpreted as samples at their locations, or averages over regions.
We provide convenience sub-sampling methods to help tailor the outputs towards
specific kinds of observables, and also a convenience method that generates outputs
on a HEALPix grid [@Gorski2005].


Finally, `cosmotile` is tested against analytic predictions. For example, we ensure
that angular power spectra on the lightcone shell are reproduced given known 3D Gaussian random fields [produced with `powerbox` @Murray2018], within a well-defined range of validity (see Figure 1).

![Comparison of a 3D periodic Gaussian Random Field with band-limited power-law power
spectrum sampled onto a HEALPix shell against the theoretical
prediction of the angular power spectrum in the thin-shell
limit. The solid line is the mean of 32 realisations and the shaded bands span the
16th to 84th percentiles of realisations. Within the window of validity, the `cosmotile` conversion matches the prediction
very well. At larger scales the input box does not contain the required
modes, so power is missing; at smaller scales the true signal has fallen away and the
measurement flattens onto an aliasing floor.](../docs/figures/validity_window_paper.pdf)

# Performance

The key computational operation in `cosmotile` is the interpolation of the 3D box to
the output coordinates $\mathbf{x}$.
This is a gather operation: a weighted sum of $(p+1)^3$ cells per output sample, where
$p$ is the B-spline order. A modest lightcone of 50 HEALPix shells with `NSIDE=128`
requires about 10 million such samples (without sub-sampling), which at third order is
some 600 million multiply-adds (between 0.03-3 seconds of walltime depending on API/kernel, specified below).
In `cosmotile` there are three separate kernels to perform this gather operation: under
the `numpy` API one can choose a base `scipy` [@Virtanen2020] kernel or an
optimized `numba` [@Lam2015] kernel, which is used by default on the CPU. The JAX
[@Jax2018] API implements its own kernel that may be used on the CPU or GPU.

Figure 2 shows the measured throughput (in Mpix/s, where the pixel count is dependent
only on the *output* size), as timed on a mid-grade laptop with power-limited GPU
(NVIDIA A2000). While the GPU provides substantial acceleration, it is not always the
right choice: its benefit degrades for higher-order interpolation and small input/output
sizes. Furthermore, due to the need to compile the JAX code, it is unlikely to be
beneficial for single-shell computations.

![Performance of `cosmotile` over various axes, as measured on a mid-grade laptop
with power-limited NVIDIA A2000 GPU. Throughput is measured in output coordinates per
second (Mpix/s). Throughput decreases with increasing interpolation order, and is
higher on GPU than the default `numba` CPU algorithm by a factor of about 10. Throughput
remains essentially constant with increasing input and
output size.](../docs/figures/throughput_scaling.pdf)

# Research Impact Statement

This project is used by the widely-used `21cmFAST` simulator, as of v4.
That code has in turn been cited 41 times in one year. It is difficult to say how
many of those references were specifically using the *angular* lightcones that
`cosmotile` enables, though it is known that at least one has [@Guo2026].
It is our hope that, due to its ability to be injected within the simulation loop,
`cosmotile` can be a useful resource for all grid-based simulators in the future.

# AI Usage Disclosure

Claude Code was used heavily in the upgrade of this code from v0.2.0 to v0.3.0, of which
the primary features are the `JAX` API and the extended analytical tests. These
analytical tests serve as the main way that correctness of the AI-generated content was
verified (along with human review). As AI was brought to this project after it was
already somewhat mature, an existing suite of tests also guardrailed these features.
The *quality* of the code generation was overseen by the authors.
Claude Code also updated much of the existing documentation, including adding the
performance documentation. The results therein are backed by scripts included in the
repo for reproducibility.
Claude was also used to setup the structure of this paper and offer bullet-point ideas for content (frankly, most of which were ignored).
Final content is almost entirely the authors' own, and *entirely* the authors' responsibility.

# Acknowledgements

SGM has received funding from the European Union’s Horizon 2020 research and innovation
programme under the Marie Skłodowska-Curie grant agreement No 101067043.
PLP has received funding through NSF award No. 2206602.

# References
