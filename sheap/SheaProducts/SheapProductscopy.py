"""
SheaProducts Handling
====================

Post-processing of fitted and sampled spectral parameters.

Supports:
    - Individual object posterior calculations.
    - Memory-controlled JAX batching across objects.
    - Batched continuum measurements.
    - Classical and kinematic combined line products.
    - Optional transfer of posterior products to CPU memory.
"""

from __future__ import annotations

__author__ = "felavila"

__all__ = ["SheaProducts"]

from typing import Optional, Iterable
from copy import deepcopy

import numpy as np
import jax
import jax.numpy as jnp

from jax import jit, vmap
from tqdm import tqdm

from sheap.Profiles.Utils import make_fused_profiles

from sheap.SheaProducts.Utils.MasterCombineProfile import (MasterCombineProfile,)

from sheap.SheaProducts.Utils.ExtractBasicParamsSampled import (extract_basic_params_sampled,)

from sheap.SheaProducts.Utils.ExtractBasicParams import (extract_basic_params_single,)

from sheap.Utils.Constants import (DEFAULT_BOL_CORRECTIONS,DEFAULT_SINGLE_EPOCH_ESTIMATORS,DEFAULT_C_KMS,)


class SheaProducts:

    _BASE_REQUIRED = ("model", "dependencies", "spectra", "mask", "sheapmodel","method",)

    # These quantities have a posterior sample axis.
    # Other fields are considered static model metadata.
    _SAMPLED_NUMERIC_KEYS = ("flux", "fwhm", "fwhm_kms", "center", "amplitude", "eqw",)

    def __init__(self,*, samplerclass: Optional[object] = None, model=None, dependencies=None, spectra=None, mask=None, sheapmodel=None, method=None, d=None, BOL_CORRECTIONS=None,
        SINGLE_EPOCH_ESTIMATORS=None,C_KMS=None,**extra,):

        self.BOL_CORRECTIONS = (DEFAULT_BOL_CORRECTIONS if BOL_CORRECTIONS is None else BOL_CORRECTIONS)

        self.SINGLE_EPOCH_ESTIMATORS = (DEFAULT_SINGLE_EPOCH_ESTIMATORS if SINGLE_EPOCH_ESTIMATORS is None else SINGLE_EPOCH_ESTIMATORS)

        self.C_KMS = (DEFAULT_C_KMS if C_KMS is None else C_KMS)

        if samplerclass is not None:
            self._from_any(samplerclass)

        manual = dict(model=model, dependencies=dependencies, spectra=spectra, mask=mask, sheapmodel=sheapmodel, method=method, d=d,)

        manual.update(extra)

        for name, value in manual.items():

            if value is None:
                continue

            if getattr(self, name, None) is None:
                setattr(self, name, value)

        self._require(self._BASE_REQUIRED)

        # --------------------------------------------------
        # General configuration
        # --------------------------------------------------

        self.wavelength_grid = jnp.linspace(0, 20_000,20_000,)

        self.LINES_TO_COMBINE = ["Halpha", "Hbeta", "MgII", "CIV",]

        self.limit_velocity = 150.0

        # --------------------------------------------------
        # Model registry
        # --------------------------------------------------

        self.by_region = self.sheapmodel.group_by("region")

        # Preserve the original continuum-region ordering.
        continuum_regions = [key for key in self.by_region if key in ("fe", "continuum", "host", "balmer",)]

        continuum_functions = np.concatenate([self.by_region[key].profile_functions for key in continuum_regions])

        self._full_cont_raw = make_fused_profiles(
            continuum_functions
        )

        self._cont_raw = (self.by_region["continuum"].combined_profile)

        # --------------------------------------------------
        # Continuum evaluators
        # --------------------------------------------------

        # Different wavelength arrays for each sample.
        self.full_cont_profile = jit(vmap(self._full_cont_raw,in_axes=(0, 0),))

        # Shared wavelength array across samples.
        self.full_cont_profile_NONE = jit(vmap(self._full_cont_raw,in_axes=(None, 0),))

        self.cont_profile = jit(vmap(self._cont_raw,in_axes=(None, 0),))

        self.full_cont_idx = np.concatenate([self.by_region[key].flat_param_indices_global for key in continuum_regions])

        self._continuum_idx = np.asarray(self.by_region["continuum"].flat_param_indices_global,dtype=np.int64,)

        # --------------------------------------------------
        # Broad and narrow emission lines
        # --------------------------------------------------

        self.lines_broad = getattr(self.by_region.get("broad"),"lines",[],)

        n_broad = len(self.lines_broad)

        n_narrow = len(getattr(self.by_region.get("narrow"),"lines",[],))

        # --------------------------------------------------
        # Combined profiles
        # --------------------------------------------------

        self.MC = MasterCombineProfile(LINES_TO_COMBINE=self.LINES_TO_COMBINE,limit_velocity=self.limit_velocity, C_KMS=self.C_KMS, full_cont_profile=self.full_cont_profile,
            full_cont_profile_NONE=(self.full_cont_profile_NONE), n_broad=n_broad, n_narrow=n_narrow,)

        # --------------------------------------------------
        # Parallel evaluators
        # --------------------------------------------------

        self._build_parallel_evaluators()

    # ======================================================
    # INITIALIZATION HELPERS
    # ======================================================

    def _from_any(self, src: object) -> None:

        if src.__class__.__name__ in ("Sheapectral","NSheapectral",):

            model = src.fitting_class.model
            spectra = src.spectra

            src = src.result

            src.model = model
            src.spectra = spectra
            src.method = "single"

        for name in self._BASE_REQUIRED:

            setattr(self, name, getattr(src, name, None),)

        if hasattr(src, "BOL_CORRECTIONS"):

            self.BOL_CORRECTIONS = (src.BOL_CORRECTIONS)

        if hasattr(src, "SINGLE_EPOCH_ESTIMATORS"):

            self.SINGLE_EPOCH_ESTIMATORS = (src.SINGLE_EPOCH_ESTIMATORS)

        if hasattr(src, "C_KMS"):

            self.C_KMS = src.C_KMS

    def _require(self, names: Iterable[str]) -> None:

        missing = [name for name in names if getattr(self, name, None) is None]

        if missing:

            raise ValueError(
                f"SheaProducts is missing required "
                f"fields: {missing}")

    def _build_parallel_evaluators(self):

        """
        Build reusable JAX evaluators.

        The continuum evaluators are vectorized over
        objects and posterior samples.

        Functions are constructed once to improve
        reuse of compiled JAX executables.
        """

        self._bol_wavelengths = jnp.asarray([float(wave) for wave in self.BOL_CORRECTIONS])

        self._bol_wavelengths_host = np.asarray(self._bol_wavelengths)

        # --------------------------------------------------
        # Continuum evaluation
        # --------------------------------------------------

        # Input:
        #
        # wavelengths : (N_wavelengths,)
        # samples     : (N_objects, N_samples, N_params)
        #
        # Output:
        #
        # (N_objects, N_samples, N_wavelengths)

        continuum_batched = vmap(vmap(self._cont_raw,in_axes=(None, 0),), in_axes=(None, 0),)

        self._batched_continuum = jit(continuum_batched)

        # --------------------------------------------------
        # Wavelength coverage
        # --------------------------------------------------

        def wavelength_coverage(wavelength,mask,targets,):

            # wavelength : (N_objects, N_pixels)
            # mask       : (N_objects, N_pixels)
            # targets    : (N_wavelengths,)

            coverage = jnp.isclose(wavelength[:, None, :], targets[None, :, None],atol=2.0,)

            coverage = (coverage & ~mask[:, None, :])

            return jnp.any(coverage, axis=-1,)

        self._batched_wavelength_coverage = jit(wavelength_coverage)

    # ======================================================
    # ORIGINAL SINGLE-OBJECT PRODUCTS
    # ======================================================

    def calculate_sheap_products_sampled(self, idx, samples, combine=True, extra_products=False,**kwargs,):

        """
        Original sequential implementation.

        Calculate posterior products for one object.

        Parameters
        ----------
        idx : int
            Index of the object.

        samples : array
            Physical parameter samples with shape
            (N_samples, N_params).

        combine : bool
            Calculate combined line products.

        Returns
        -------
        dict
            Posterior products for the selected object.
        """

        wi = self.spectra[idx, 0, :]
        mi = self.mask[idx, :]

        luminosity_distance = 0

        products = extract_basic_params_sampled(
            sheapmodel=self.sheapmodel,
            wavelength=wi,
            mask=mi,
            samples=samples,
            continuum_idx_all=self.full_cont_idx,
            cont_profile_all=self.full_cont_profile,
            cont_profile=self.cont_profile,
            luminosity_distance=luminosity_distance,
            BOL_CORRECTIONS=self.BOL_CORRECTIONS,
            C_KMS=self.C_KMS,
            wavelength_grid=self.wavelength_grid,
        )

        if combine:

            full_cont_params = samples[
                :, self.full_cont_idx
            ]

            all_params = self.MC.combine_both(
                products["basic_params"],
                luminosity_distance,
                full_cont_params,
            )

            products = {
                **all_params,
                **products,
            }

        return products

    # ======================================================
    # PARALLEL BASIC PRODUCTS
    # ======================================================

    def _extract_basic_products_batch(self, samples,):

        """
        Extract basic emission-line products for an
        object batch.

        The object and sample axes are temporarily
        merged so that the existing numerical functions
        can process all realizations together.

        Input
        -----
        samples:
            (N_objects, N_samples, N_params)

        Output
        ------
        Numerical quantities:
            (N_objects, N_samples, N_lines)

        Static model metadata remain unchanged.
        """

        if samples.ndim != 3:

            raise ValueError(
                "samples must have shape "
                "(N_objects, N_samples, N_params)."
            )

        n_objects, n_samples, n_params = (samples.shape)

        # --------------------------------------------------
        # Merge objects and posterior samples
        # --------------------------------------------------

        samples_flat = samples.reshape(n_objects * n_samples,n_params,)

        # --------------------------------------------------
        # Reuse the original numerical engine
        # --------------------------------------------------

        products = extract_basic_params_sampled(sheapmodel=self.sheapmodel, wavelength=None, mask=None,
            samples=samples_flat, continuum_idx_all=self.full_cont_idx, cont_profile_all=self.full_cont_profile, cont_profile=self.cont_profile,
            BOL_CORRECTIONS=self.BOL_CORRECTIONS, C_KMS=self.C_KMS, wavelength_grid=self.wavelength_grid,
            calculate_fcont=False,)

        basic_params = products["basic_params"]

        # --------------------------------------------------
        # Restore object and sample axes
        # --------------------------------------------------

        for region_products in basic_params.values():

            for key in self._SAMPLED_NUMERIC_KEYS:

                if key not in region_products:
                    continue

                value = region_products[key]

                expected_size = (n_objects * n_samples)

                if value.shape[0] != expected_size:

                    raise ValueError(
                        f"Unexpected shape for {key}: "
                        f"{value.shape}. Expected leading "
                        f"dimension {expected_size}."
                    )

                region_products[key] = value.reshape(n_objects,n_samples,*value.shape[1:],)

        return basic_params

    # ======================================================
    # PARALLEL CONTINUUM PRODUCTS
    # ======================================================

    def _calculate_fcont_batch(self, indices,samples,):

        """
        Calculate monochromatic continuum fluxes for
        an object batch.

        Each object retains its individual wavelength
        coverage and mask.

        Returns a list of dictionaries, one per object.
        """

        indices = np.asarray(indices, dtype=np.int64,)

        if self._bol_wavelengths_host.size == 0:

            return [
                {}
                for _ in range(len(indices))
            ]

        wavelength = jnp.asarray(self.spectra[indices, 0, :])

        mask = jnp.asarray(self.mask[indices, :], dtype=bool,)

        continuum_params = samples[:, :, self._continuum_idx]

        # --------------------------------------------------
        # Evaluate all continuum wavelengths
        # --------------------------------------------------

        flux = self._batched_continuum(self._bol_wavelengths,continuum_params,)

        # --------------------------------------------------
        # Determine the coverage of each object
        # --------------------------------------------------

        coverage = (self._batched_wavelength_coverage(wavelength, mask, self._bol_wavelengths,))

        # Synchronize and transfer only compact outputs.
        flux, coverage = jax.device_get((flux, coverage))

        results = []

        for i in range(len(indices)):

            fcont = {}

            for j, wave in enumerate(self._bol_wavelengths_host):

                if not coverage[i, j]:
                    continue

                wstr = str(int(wave))

                fcont[wstr] = np.asarray(flux[i, :, j]).squeeze()

            results.append(fcont)

        return results

    # ======================================================
    # OBJECT EXTRACTION
    # ======================================================

    def _extract_object_products(
        self,
        basic_params,
        idx,
    ):

        """
        Recover the original per-object dictionary
        structure from batched products.

        Numerical quantities are indexed along the
        object axis. Static metadata are copied.
        """

        result = {}

        for region, region_products in (
            basic_params.items()
        ):

            result[region] = {}

            for key, value in (
                region_products.items()
            ):

                if key in self._SAMPLED_NUMERIC_KEYS:

                    object_value = value[idx]

                    # Avoid retaining an entire NumPy
                    # batch through a single array view.
                    if isinstance(
                        object_value,
                        np.ndarray,
                    ):

                        object_value = (
                            object_value.copy()
                        )

                    result[region][key] = (
                        object_value
                    )

                else:

                    result[region][key] = (
                        deepcopy(value)
                    )

        return result

    # ======================================================
    # MEMORY MANAGEMENT
    # ======================================================

    @staticmethod
    def _pad_object_chunk(
        chunk,
        target_size,
    ):

        """
        Pad the final object batch to preserve a
        constant shape across compiled executions.

        The repeated objects are discarded before
        constructing the final posterior dictionary.
        """

        actual_size = int(chunk.shape[0])

        if actual_size == 0:

            raise ValueError(
                "Cannot process an empty object batch."
            )

        if actual_size > target_size:

            raise ValueError(
                "Chunk exceeds the target batch size."
            )

        if actual_size == target_size:

            return chunk, actual_size

        padding = np.repeat(
            chunk[-1:],
            target_size - actual_size,
            axis=0,
        )

        chunk = np.concatenate(
            (
                chunk,
                padding,
            ),
            axis=0,
        )

        return chunk, actual_size

    @staticmethod
    def _pad_object_indices(
        indices,
        target_size,
    ):

        actual_size = len(indices)

        if actual_size == target_size:
            return indices

        padding = np.repeat(
            indices[-1:],
            target_size - actual_size,
        )

        return np.concatenate(
            (
                indices,
                padding,
            )
        )

    @staticmethod
    def _synchronize_products(
        products,
        return_numpy=True,
    ):

        """
        Synchronize all JAX arrays inside a nested
        products dictionary.

        When return_numpy=True, device arrays are
        transferred to host memory.
        """

        if return_numpy:

            return jax.device_get(
                products
            )

        def synchronize_leaf(value):

            if isinstance(value, jax.Array):

                value.block_until_ready()

            return value

        return jax.tree_util.tree_map(
            synchronize_leaf,
            products,
        )

    # ======================================================
    # MAIN PARALLEL IMPLEMENTATION
    # ======================================================

    def calculate_sheap_products_sampled_parallel(self,samples, names, *, object_indices=None,
        object_batch_size=4, combine=True, return_numpy=True, progress=True, pad_last_batch=True, **kwargs,):

        """
        Calculate posterior products using
        memory-controlled JAX batching.

        Basic products and continuum measurements
        are vectorized across objects.

        Combined profiles are currently processed
        sequentially across objects to preserve their
        independent wavelength integration grids.

        Parameters
        ----------
        samples : array
            Physical posterior samples.

            Shape:
                (N_objects, N_samples, N_params)

        names : sequence
            Object identifiers.

        object_indices : sequence, optional
            Original object indices used to access
            self.spectra and self.mask.

            If None, assumes samples correspond to
            the first N_objects spectra.

        object_batch_size : int or None
            Number of objects processed together.

            None processes all objects in one batch.
            This is not recommended for large
            memory-intensive datasets.

        combine : bool
            Compute combined emission-line products.

        return_numpy : bool
            Transfer final JAX arrays to CPU memory.

            False preserves the native array types,
            which may include both NumPy and JAX
            arrays.

        progress : bool
            Display the tqdm progress bar.

        pad_last_batch : bool
            Pad the final incomplete batch to avoid
            introducing a second batch shape.

        Returns
        -------
        dict
            Posterior dictionary with one entry per
            object name.

            {
                name: {
                    "basic_params": ...,
                    "Fcont": ...,
                    "samples_phys": ...,
                    ...
                }
            }
        """

        # --------------------------------------------------
        # Keep the full posterior input in host memory.
        # Only transfer individual chunks to the GPU.
        # --------------------------------------------------

        samples = np.asarray(
            jax.device_get(samples)
        )

        names = list(names)

        # --------------------------------------------------
        # Validation
        # --------------------------------------------------

        if samples.ndim != 3:

            raise ValueError(
                "samples must have shape "
                "(N_objects, N_samples, N_params). "
                f"Received {samples.shape}."
            )

        n_objects, n_samples, n_params = (
            samples.shape
        )

        if len(names) != n_objects:

            raise ValueError(
                "The number of names must match "
                "the number of objects."
            )

        if n_objects == 0:

            return {}

        if n_samples == 0:

            raise ValueError(
                "No posterior samples were provided."
            )

        if n_params == 0:

            raise ValueError(
                "No posterior parameters were provided."
            )

        if object_indices is None:

            object_indices = np.arange(
                n_objects,
                dtype=np.int64,
            )

        object_indices = np.asarray(
            object_indices,
            dtype=np.int64,
        )

        if object_indices.shape != (n_objects,):

            raise ValueError(
                "object_indices must have shape "
                f"({n_objects},)."
            )

        if np.any(object_indices < 0):

            raise IndexError(
                "Negative object indices are not supported."
            )

        if np.any(
            object_indices >= len(self.spectra)
        ):

            raise IndexError(
                "An object index exceeds the "
                "available spectra."
            )

        if np.any(
            object_indices >= len(self.mask)
        ):

            raise IndexError(
                "An object index exceeds the "
                "available masks."
            )

        if object_batch_size is None:

            object_batch_size = n_objects

        object_batch_size = int(
            object_batch_size
        )

        if object_batch_size <= 0:

            raise ValueError(
                "object_batch_size must be positive."
            )

        object_batch_size = min(
            object_batch_size,
            n_objects,
        )

        posterior = {}

        # --------------------------------------------------
        # Controlled object batching
        # --------------------------------------------------

        with tqdm(
            total=n_objects,
            desc="Getting posterior-params",
            disable=not progress,
        ) as pbar:

            for start in range(
                0,
                n_objects,
                object_batch_size,
            ):

                stop = min(
                    start + object_batch_size,
                    n_objects,
                )

                chunk = samples[start:stop]

                indices_chunk = (
                    object_indices[start:stop]
                )

                actual_size = stop - start

                # ------------------------------------------
                # Pad final batch
                # ------------------------------------------

                if pad_last_batch:

                    chunk, actual_size = (
                        self._pad_object_chunk(
                            chunk,
                            object_batch_size,
                        )
                    )

                    indices_chunk = (
                        self._pad_object_indices(
                            indices_chunk,
                            object_batch_size,
                        )
                    )

                # ------------------------------------------
                # Transfer current chunk to GPU
                # ------------------------------------------

                chunk_device = jnp.asarray(
                    chunk
                )

                # ------------------------------------------
                # Batched basic products
                # ------------------------------------------

                basic_batch = (
                    self._extract_basic_products_batch(
                        chunk_device
                    )
                )

                # ------------------------------------------
                # Batched continuum products
                # ------------------------------------------

                fcont_batch = (
                    self._calculate_fcont_batch(
                        indices_chunk,
                        chunk_device,
                    )
                )

                # ------------------------------------------
                # Restore individual object dictionaries
                # ------------------------------------------

                for i in range(actual_size):

                    name_i = names[start + i]

                    basic = (
                        self._extract_object_products(
                            basic_batch,
                            i,
                        )
                    )

                    full_samples = chunk_device[i]

                    products = {
                        "basic_params": basic,
                        "Fcont": fcont_batch[i],
                    }

                    # --------------------------------------
                    # Combined emission-line products
                    # --------------------------------------

                    if combine:

                        full_cont_params = (
                            full_samples[
                                :, self.full_cont_idx
                            ]
                        )

                        combined = (
                            self.MC.combine_both(
                                basic,
                                0,
                                full_cont_params,
                            )
                        )

                        products = {
                            **combined,
                            **products,
                        }

                    # --------------------------------------
                    # Preserve physical posterior samples
                    # --------------------------------------

                    if return_numpy:

                        products["samples_phys"] = (
                            samples[start + i].copy()
                        )

                    else:

                        products["samples_phys"] = (
                            full_samples
                        )

                    # --------------------------------------
                    # Synchronization and CPU transfer
                    # --------------------------------------

                    products = (
                        self._synchronize_products(
                            products,
                            return_numpy=return_numpy,
                        )
                    )

                    posterior[name_i] = products

                    # --------------------------------------
                    # Release temporary references
                    # --------------------------------------

                    if combine:

                        del combined
                        del full_cont_params

                    del products
                    del full_samples
                    del basic

                    pbar.update(1)

                # ------------------------------------------
                # Release batch references
                # ------------------------------------------

                del chunk_device
                del basic_batch
                del fcont_batch
                del chunk
                del indices_chunk

        return posterior