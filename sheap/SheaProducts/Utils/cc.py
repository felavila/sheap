"""
Extract Basic Params Sampled
============================

Memory-controlled extraction of physical quantities
from sampled SHEAP parameters.

Supports:
    - Individual emission-line profiles.
    - Grouped SPAF profiles.
    - Cached model metadata.
    - Cached JAX numerical evaluators.
    - Batched posterior calculations.
    - Controlled GPU memory usage.
"""

from __future__ import annotations

__author__ = "felavila"

__all__ = [
    "BasicProductsSampled",
    "extract_basic_params_sampled",
]

from dataclasses import dataclass
from functools import lru_cache
from copy import deepcopy
from typing import Callable, Optional

import numpy as np
import jax
import jax.numpy as jnp

from jax import jit

from sheap.Profiles.Profiles import (PROFILE_LINE_FUNC_MAP,)

from sheap.Profiles.Utils import (make_integrator,)

from sheap.SheaProducts.Utils.CombineUtils import (make_batch_fwhm_split,)

from sheap.Utils.Constants import (DEFAULT_BOL_CORRECTIONS,DEFAULT_C_KMS,)

from sheap.Utils.BasicFunctions import (calc_fwhm_kms,)


# ============================================================
# CONFIGURATION
# ============================================================

SAMPLED_NUMERIC_KEYS = ("flux", "fwhm", "fwhm_kms","center","amplitude","eqw",)

CONTINUUM_REGIONS = ("fe","continuum","host","balmer",)


# ============================================================
# PROFILE REGISTRY
# ============================================================

@dataclass
class ProfileRegistry:

    """
    Static information required to evaluate a group
    of emission-line profiles.

    Constructed once for each SHEAP model.
    """

    region: str

    profile_name: str

    line_names: tuple

    components: tuple

    rest_frame_centers: np.ndarray

    parameter_indices: np.ndarray

    parameter_builder: Callable

    evaluator: Callable


# ============================================================
# CACHED PROFILE EVALUATORS
# ============================================================

@lru_cache(maxsize=None)
def _get_profile_evaluators(profile_name):

    """
    Build reusable numerical functions for a
    particular emission-line profile.

    The functions are cached across instances
    and posterior calculations.
    """

    profile_fn = PROFILE_LINE_FUNC_MAP[profile_name]

    batch_fwhm = make_batch_fwhm_split(profile_name)

    integrator = make_integrator(profile_fn,method="vmap",)

    return (profile_fn,batch_fwhm,integrator,)


# ============================================================
# PARAMETER BUILDERS
# ============================================================

def _make_individual_parameter_builder(n_profile_params,):

    """
    Build an evaluator for non-grouped profiles.

    Input
    -----
    params:
        (N_samples, N_group_params)

    Output
    ------
    (N_samples, N_lines, N_profile_params)
    """

    def build(params):

        return params.reshape(params.shape[0],-1,n_profile_params,)

    return build


def _make_spaf_parameter_builder(sp, idx_param, params_names,C_KMS=DEFAULT_C_KMS,):

    """
    Construct a reusable parameter builder for a
    grouped SPAF profile.

    The amplitude relations, rest-frame centers
    and parameter positions are determined once.

    Preserves the existing SHEAP transformation
    from velocity space to wavelength space.
    """

    idx_param = np.asarray(idx_param, dtype=np.int64,)

    names = np.asarray(params_names)[idx_param]

    amplitude_relations = tuple(sp.amplitude_relations)

    amplitude_index = [i for i, name in enumerate(names) if "amplitude" in name]

    if not amplitude_index:
        raise ValueError(
            "No amplitude parameters were found "
            "in the grouped profile.")

    # Preserve the amplitude mapping used by the
    # original SHEAP implementation.
    ind_amplitude_index = {relation[2] for relation in amplitude_relations}

    if len(ind_amplitude_index) != len(amplitude_index):

        raise ValueError(
            "Inconsistent grouped-profile "
            "amplitude relations."
        )

    dic_amp = {i: ii for i, ii in zip(ind_amplitude_index, amplitude_index,)}

    idx_shift = max(amplitude_index) + 1

    # Static arrays describing every line in
    # this grouped profile.
    amp_indices = np.asarray([dic_amp[relation[2]] for relation in amplitude_relations], dtype=np.int64,)

    amp_factors = np.asarray([relation[1] for relation in amplitude_relations])

    rest_centers = np.asarray(sp.center)

    if rest_centers.size != len(amplitude_relations):

        raise ValueError(
            "Inconsistent number of rest-frame "
            "centers and amplitude relations.")

    rest_centers = rest_centers.reshape(-1)

    def build(params):

        # params:
        # (N_samples, N_group_params)

        # --------------------------------------------
        # Amplitudes
        # --------------------------------------------

        amplitudes = (params[:, amp_indices]* amp_factors[None, :])

        # --------------------------------------------
        # Wavelength centers
        # --------------------------------------------

        velocity_shift = params[:, idx_shift]

        centers = (rest_centers[None, :]* (1.0 + velocity_shift[:, None] / C_KMS))

        velocity_extras = (10 ** params[:, idx_shift + 1:])

        extras = (velocity_extras[:, None, :] * centers[:, :, None]/ C_KMS)


        return jnp.concatenate((amplitudes[:, :, None], centers[:, :, None], extras,), axis=-1,)

    return build


# ============================================================
# NUMERICAL KERNEL
# ============================================================

def _make_products_evaluator(profile_name, parameter_builder,cont_profile_all,C_KMS=DEFAULT_C_KMS,):

    """
    Construct a compiled numerical evaluator.

    The complete calculation is compiled together,
    including the parameter transformation,
    integration, FWHM and continuum evaluation.
    """

    (profile_fn,batch_fwhm, integrator,) = _get_profile_evaluators(profile_name)

    @jit
    def evaluate(wavelength_grid, params, cont_params_all,):

        # --------------------------------------------
        # Build physical profile parameters
        # --------------------------------------------

        params_by_line = parameter_builder(
            params
        )

        # Shape:
        # (N_samples, N_lines, N_profile_params)

        amplitudes = params_by_line[
            :, :, 0
        ]

        centers = params_by_line[
            :, :, 1
        ]

        shape_params = jnp.abs(
            params_by_line[:, :, 2:]
        )

        # --------------------------------------------
        # Integrated flux
        # --------------------------------------------

        flux = integrator(
            wavelength_grid,
            params_by_line,
        )

        # --------------------------------------------
        # FWHM in wavelength units
        # --------------------------------------------

        fwhm = batch_fwhm(
            amplitudes,
            centers,
            shape_params,
        )

        # --------------------------------------------
        # FWHM in km/s
        # --------------------------------------------

        fwhm_kms = jnp.abs(
            calc_fwhm_kms(
                fwhm,
                C_KMS,
                centers,
            )
        )

        # --------------------------------------------
        # Continuum at the line centers
        # --------------------------------------------

        continuum = cont_profile_all(
            centers,
            cont_params_all,
        )

        # --------------------------------------------
        # Equivalent widths
        # --------------------------------------------

        eqw = flux / continuum

        # Return only the derived quantities.
        # Do not retain reconstructed flux profiles.

        return {
            "flux": flux,
            "fwhm": fwhm,
            "fwhm_kms": fwhm_kms,
            "center": centers,
            "amplitude": amplitudes,
            "eqw": eqw,
        }

    return evaluate


# ============================================================
# MAIN BASIC PRODUCTS ENGINE
# ============================================================

class BasicProductsSampled:

    """
    Reusable engine for extracting sampled SHEAP
    emission-line products.

    The model structure and compiled evaluators
    are initialized only once.

    Parameters
    ----------
    sheapmodel:
        SHEAP model containing the profile metadata.

    continuum_idx_all:
        Global parameter indices for the complete
        continuum model.

    cont_profile_all:
        Batched complete continuum evaluator.

    cont_profile:
        Batched AGN continuum evaluator.

    wavelength_grid:
        Grid used to integrate emission-line profiles.

    integration_batch_size:
        Maximum number of parameter realizations
        processed by one numerical kernel.

        None evaluates all realizations together.
    """

    NUMERIC_KEYS = SAMPLED_NUMERIC_KEYS

    def __init__(
        self,
        sheapmodel,
        continuum_idx_all,
        cont_profile_all,
        cont_profile,
        wavelength_grid=None,
        BOL_CORRECTIONS=None,
        C_KMS=DEFAULT_C_KMS,
        integration_batch_size=32,
    ):

        self.sheapmodel = sheapmodel

        self.continuum_idx_all = np.asarray(
            continuum_idx_all,
            dtype=np.int64,
        )

        self.cont_profile_all = (
            cont_profile_all
        )

        self.cont_profile = cont_profile

        self.C_KMS = C_KMS

        self.BOL_CORRECTIONS = (
            DEFAULT_BOL_CORRECTIONS
            if BOL_CORRECTIONS is None
            else BOL_CORRECTIONS
        )

        self.integration_batch_size = (
            integration_batch_size
        )

        if wavelength_grid is None:

            wavelength_grid = jnp.linspace(
                0,
                20_000,
                20_000,
            )

        self.wavelength_grid = jnp.asarray(
            wavelength_grid
        )

        # --------------------------------------------
        # Cache model metadata
        # --------------------------------------------

        self.by_region = (
            self.sheapmodel.group_by("region")
        )

        self.idx_cont = np.asarray(
            self.by_region[
                "continuum"
            ].flat_param_indices_global,
            dtype=np.int64,
        )

        self.registry = {}

        self.region_metadata = {}

        self._build_registry()

    # ========================================================
    # MODEL REGISTRY
    # ========================================================

    def _build_registry(self):

        """
        Build static model metadata and numerical
        evaluators for every emission-line region.
        """

        self.registry.clear()

        self.region_metadata.clear()

        for region, region_group in (
            self.by_region.items()
        ):

            if region in CONTINUUM_REGIONS:

                continue

            self.registry[region] = []

            grouped_profiles = (
                region_group.group_by(
                    "profile_name"
                )
            )

            for profile_name, prof_group in (
                grouped_profiles.items()
            ):

                if "_" in profile_name:

                    self._register_grouped_profile(
                        region,
                        profile_name,
                        prof_group,
                    )

                else:

                    self._register_individual_profile(
                        region,
                        profile_name,
                        prof_group,
                    )

            if self.registry[region]:

                self._build_region_metadata(
                    region
                )

            else:

                del self.registry[region]

    # ========================================================
    # INDIVIDUAL PROFILES
    # ========================================================

    def _register_individual_profile(
        self,
        region,
        profile_name,
        prof_group,
    ):

        profile_fn = (
            PROFILE_LINE_FUNC_MAP[
                profile_name
            ]
        )

        indices = np.asarray(
            prof_group.flat_param_indices_global,
            dtype=np.int64,
        )

        line_names = tuple(
            line.line_name
            for line in prof_group.lines
        )

        components = tuple(
            line.component
            for line in prof_group.lines
        )

        rest_frame_centers = np.asarray(
            [
                line.centers
                for line in prof_group.lines
            ]
        ).ravel()

        parameter_builder = (
            _make_individual_parameter_builder(
                profile_fn.n_params
            )
        )

        evaluator = _make_products_evaluator(
            profile_name=profile_name,
            parameter_builder=parameter_builder,
            cont_profile_all=self.cont_profile_all,
            C_KMS=self.C_KMS,
        )

        entry = ProfileRegistry(
            region=region,
            profile_name=profile_name,
            line_names=line_names,
            components=components,
            rest_frame_centers=rest_frame_centers,
            parameter_indices=indices,
            parameter_builder=parameter_builder,
            evaluator=evaluator,
        )

        self.registry[region].append(
            entry
        )

    # ========================================================
    # GROUPED SPAF PROFILES
    # ========================================================

    def _register_grouped_profile(
        self,
        region,
        profile_name,
        prof_group,
    ):

        _, subprof = profile_name.split(
            "_",
            1,
        )

        params_names = (
            prof_group._master_param_names
        )

        profile_indices = (
            prof_group
            .global_profile_params_index_list
        )

        for sp, idx_param in zip(
            prof_group.lines,
            profile_indices,
        ):

            parameter_indices = np.asarray(
                idx_param,
                dtype=np.int64,
            )

            parameter_builder = (
                _make_spaf_parameter_builder(
                    sp=sp,
                    idx_param=parameter_indices,
                    params_names=params_names,
                    C_KMS=self.C_KMS,
                )
            )

            evaluator = (
                _make_products_evaluator(
                    profile_name=subprof,
                    parameter_builder=parameter_builder,
                    cont_profile_all=self.cont_profile_all,
                    C_KMS=self.C_KMS,
                )
            )

            line_names = tuple(
                sp.region_lines
            )

            components = tuple(
                [sp.component] * len(line_names)
            )

            rest_frame_centers = np.asarray(
                sp.center
            ).ravel()

            entry = ProfileRegistry(
                region=region,
                profile_name=subprof,
                line_names=line_names,
                components=components,
                rest_frame_centers=rest_frame_centers,
                parameter_indices=parameter_indices,
                parameter_builder=parameter_builder,
                evaluator=evaluator,
            )

            self.registry[region].append(
                entry
            )

    # ========================================================
    # REGION METADATA
    # ========================================================

    def _build_region_metadata(
        self,
        region,
    ):

        entries = self.registry[region]

        line_names = np.asarray(
            [
                name
                for entry in entries
                for name in entry.line_names
            ]
        )

        components = [
            component
            for entry in entries
            for component in entry.components
        ]

        centers = np.concatenate(
            [
                entry.rest_frame_centers
                for entry in entries
            ]
        )

        idx_by_name = {
            name: np.where(
                line_names == name
            )[0]
            for name in np.unique(line_names)
        }

        self.region_metadata[region] = {
            "lines": line_names,
            "component": components,
            "idx_by_name": idx_by_name,
            "combined": (
                [False] * len(components)
            ),
            "rest_frame_center": (
                np.atleast_2d(centers)
            ),
        }

    # ========================================================
    # BATCH MANAGEMENT
    # ========================================================

    @staticmethod
    def _pad_chunk(
        chunk,
        target_size,
    ):

        actual_size = int(
            chunk.shape[0]
        )

        if actual_size == target_size:

            return chunk, actual_size

        padding = jnp.repeat(
            chunk[-1:],
            target_size - actual_size,
            axis=0,
        )

        return (
            jnp.concatenate(
                (chunk, padding),
                axis=0,
            ),
            actual_size,
        )

    def _evaluate_chunks(
        self,
        entry,
        samples,
        integration_batch_size,
        return_numpy=True,
        pad_last_batch=True,
    ):

        """
        Evaluate a profile registry entry using
        controlled batches of parameter realizations.

        Only compact numerical products are retained.
        """

        n_samples = int(
            samples.shape[0]
        )

        if integration_batch_size is None:

            integration_batch_size = n_samples

        integration_batch_size = int(
            integration_batch_size
        )

        if integration_batch_size <= 0:

            raise ValueError(
                "integration_batch_size must "
                "be positive."
            )

        integration_batch_size = min(
            integration_batch_size,
            n_samples,
        )

        results = {
            key: []
            for key in self.NUMERIC_KEYS
        }

        for start in range(
            0,
            n_samples,
            integration_batch_size,
        ):

            stop = min(
                start + integration_batch_size,
                n_samples,
            )

            chunk = jnp.asarray(
                samples[start:stop]
            )

            actual_size = stop - start

            # ----------------------------------------
            # Pad incomplete batches
            # ----------------------------------------

            if pad_last_batch:

                chunk, actual_size = (
                    self._pad_chunk(
                        chunk,
                        integration_batch_size,
                    )
                )

            # ----------------------------------------
            # Extract only required parameters
            # ----------------------------------------

            params_chunk = chunk[
                :, entry.parameter_indices
            ]

            cont_chunk = chunk[
                :, self.continuum_idx_all
            ]

            # ----------------------------------------
            # Compiled numerical calculation
            # ----------------------------------------

            output = entry.evaluator(
                self.wavelength_grid,
                params_chunk,
                cont_chunk,
            )

            # ----------------------------------------
            # Remove padded realizations
            # ----------------------------------------

            output = {
                key: value[:actual_size]
                for key, value in output.items()
            }

            # ----------------------------------------
            # Synchronize and optionally transfer
            # ----------------------------------------

            if return_numpy:

                output = jax.device_get(
                    output
                )

            else:

                output = jax.block_until_ready(
                    output
                )

            for key in self.NUMERIC_KEYS:

                results[key].append(
                    output[key]
                )

            # ----------------------------------------
            # Release temporary references
            # ----------------------------------------

            del output
            del chunk
            del params_chunk
            del cont_chunk

        concatenate = (
            np.concatenate
            if return_numpy
            else jnp.concatenate
        )

        return {
            key: concatenate(
                values,
                axis=0,
            )
            for key, values in results.items()
        }

    # ========================================================
    # BASIC PRODUCTS
    # ========================================================

    def calculate(
        self,
        samples,
        *,
        integration_batch_size=None,
        return_numpy=True,
        pad_last_batch=True,
    ):

        """
        Calculate basic products for physical
        parameter realizations.

        Parameters
        ----------
        samples:
            (N_samples, N_global_params)

            The leading dimension may also represent
            flattened object and posterior axes.

        Returns
        -------
        dict:
            Original SHEAP basic_params structure.
        """

        if not hasattr(samples, "ndim"):

            samples = np.asarray(
                samples
            )

        if samples.ndim != 2:

            raise ValueError(
                "samples must have shape "
                "(N_samples, N_global_params). "
                f"Received {samples.shape}."
            )

        if samples.shape[0] == 0:

            raise ValueError(
                "No samples were provided."
            )

        if integration_batch_size is None:

            integration_batch_size = (
                self.integration_batch_size
            )

        concatenate = (
            np.concatenate
            if return_numpy
            else jnp.concatenate
        )

        basic_params = {}

        for region, entries in (
            self.registry.items()
        ):

            region_parts = {
                key: []
                for key in self.NUMERIC_KEYS
            }

            # ----------------------------------------
            # Evaluate profile groups
            # ----------------------------------------

            for entry in entries:

                output = (
                    self._evaluate_chunks(
                        entry=entry,
                        samples=samples,
                        integration_batch_size=(
                            integration_batch_size
                        ),
                        return_numpy=return_numpy,
                        pad_last_batch=pad_last_batch,
                    )
                )

                for key in self.NUMERIC_KEYS:

                    region_parts[key].append(
                        output[key]
                    )

                del output

            # ----------------------------------------
            # Preserve original model metadata
            # ----------------------------------------

            region_result = deepcopy(
                self.region_metadata[region]
            )

            # ----------------------------------------
            # Concatenate along the line dimension
            # ----------------------------------------

            for key in self.NUMERIC_KEYS:

                region_result[key] = concatenate(
                    region_parts[key],
                    axis=1,
                )

            basic_params[region] = (
                region_result
            )

            del region_parts

        return basic_params

    # ========================================================
    # MONOCHROMATIC CONTINUUM
    # ========================================================

    def calculate_fcont(
        self,
        wavelength,
        mask,
        samples,
        *,
        return_numpy=True,
    ):

        """
        Calculate monochromatic continuum fluxes
        for one object's posterior samples.

        Preserves the original wavelength coverage
        and mask conditions.
        """

        wavelength = jnp.asarray(
            wavelength
        )

        mask = jnp.asarray(
            mask,
            dtype=bool,
        )

        samples = jnp.asarray(
            samples
        )

        cont_params = samples[
            :, self.idx_cont
        ]

        F_cont = {}

        for wave in map(
            float,
            self.BOL_CORRECTIONS.keys(),
        ):

            wstr = str(int(wave))

            coverage = jnp.any(
                jnp.isclose(
                    wavelength,
                    wave,
                    atol=2,
                )
                & ~mask
            )

            if not bool(coverage):

                continue

            Fcont = self.cont_profile(
                jnp.array([wave]),
                cont_params,
            ).squeeze()

            if return_numpy:

                Fcont = np.asarray(
                    jax.device_get(Fcont)
                )

            else:

                Fcont.block_until_ready()

            F_cont[wstr] = Fcont

        return F_cont

    # ========================================================
    # COMPLETE SINGLE-OBJECT EXTRACTION
    # ========================================================

    def extract(
        self,
        wavelength,
        mask,
        samples,
        *,
        calculate_fcont=True,
        integration_batch_size=None,
        return_numpy=True,
        pad_last_batch=True,
    ):

        basic_params = self.calculate(
            samples,
            integration_batch_size=(
                integration_batch_size
            ),
            return_numpy=return_numpy,
            pad_last_batch=pad_last_batch,
        )

        F_cont = {}

        if calculate_fcont:

            if wavelength is None or mask is None:

                raise ValueError(
                    "wavelength and mask are required "
                    "when calculate_fcont=True."
                )

            F_cont = self.calculate_fcont(
                wavelength=wavelength,
                mask=mask,
                samples=samples,
                return_numpy=return_numpy,
            )

        return {
            "basic_params": basic_params,
            "Fcont": F_cont,
        }


# ============================================================
# BACKWARD-COMPATIBLE PUBLIC FUNCTION
# ============================================================

def extract_basic_params_sampled(
    sheapmodel,
    wavelength,
    mask,
    samples,
    continuum_idx_all,
    cont_profile_all,
    cont_profile,
    BOL_CORRECTIONS=DEFAULT_BOL_CORRECTIONS,
    C_KMS=DEFAULT_C_KMS,
    wavelength_grid=None,
    calculate_fcont=True,
    *,
    integration_batch_size=32,
    return_numpy=True,
    engine: Optional[BasicProductsSampled] = None,):

    """
    Backward-compatible interface for sampled
    physical products.

    Pass an existing BasicProductsSampled instance
    through `engine` to reuse the compiled evaluators
    and model metadata.
    """

    if engine is None:

        engine = BasicProductsSampled(
            sheapmodel=sheapmodel,
            continuum_idx_all=continuum_idx_all,
            cont_profile_all=cont_profile_all,
            cont_profile=cont_profile,
            wavelength_grid=wavelength_grid,
            BOL_CORRECTIONS=BOL_CORRECTIONS,
            C_KMS=C_KMS,
            integration_batch_size=(
                integration_batch_size
            ),
        )

    return engine.extract(
        wavelength=wavelength,
        mask=mask,
        samples=samples,
        calculate_fcont=calculate_fcont,
        integration_batch_size=(
            integration_batch_size
        ),
        return_numpy=return_numpy,
    )