"""
Master Combine Profile
======================

Memory-controlled calculation of combined emission-line
products for sampled SHEAP parameters.

Supports:
    - Classical combined profiles.
    - Kinematic combined profiles.
    - Cached JAX numerical kernels.
    - Object-level batching.
    - Posterior sample-level batching.
    - Independent wavelength grids for each object.
"""

from __future__ import annotations

__author__ = "felavila"

__all__ = [
    "MasterCombineProfile",
    "combine_classical",
    "combine_kinematic",
    "combine_fast",
]

from functools import lru_cache
from typing import Iterable

import numpy as np
import jax
import jax.numpy as jnp

from jax import jit, vmap

from sheap.Utils.BasicFunctions import calc_flux

from sheap.Utils.Constants import DEFAULT_C_KMS

from sheap.Profiles.Utils import GaussianSum

from sheap.SheaProducts.Utils.Sample_handlers import (
    concat_dicts_combine,
)

from sheap.SheaProducts.Utils.CombineUtils import (
    combine_fast,
)


# ============================================================
# CONSTANTS
# ============================================================

DEFAULT_LAMBDA_REF = {
    "Halpha": 6564.61,
    "Hbeta": 4862.68,
    "MgII": 2798.75,
    "CIV": 1549.48,
}

FWHM_TO_SIGMA = (
    2.0 * np.sqrt(2.0 * np.log(2.0))
)

CLASSICAL_NUMERIC_KEYS = (
    "flux",
    "sigma_kms",
    "fwhm_kms",
    "eqw",
)

KINEMATIC_NUMERIC_KEYS = (
    "flux",
    "fwhm",
    "fwhm_kms",
    "center",
    "amplitude",
    "eqw",
)


# ============================================================
# STATIC LINE SELECTION
# ============================================================

@lru_cache(maxsize=256)
def _get_line_indices(
    line_names,
    line,
    partial_match=False,
):

    """
    Cache line selection for a fixed model structure.
    """

    target = line.lower()

    if partial_match:

        return tuple(
            i
            for i, name in enumerate(line_names)
            if target in name.lower()
        )

    return tuple(
        i
        for i, name in enumerate(line_names)
        if target == name.lower()
    )


def _select_classical_lines(
    basic_params,
    line,
    ncomp=None,
):

    broad_params = basic_params.get(
        "broad",
        {},
    )

    line_names = tuple(
        broad_params.get("lines", [])
    )

    indices = _get_line_indices(
        line_names,
        line,
        partial_match=(line == "MgII"),
    )

    indices = np.asarray(
        indices,
        dtype=np.int64,
    )

    if indices.size < 2:
        return None

    components = np.asarray(
        broad_params["component"]
    )[indices]

    if line == "MgII" and ncomp is not None:

        selection = components == ncomp

        indices = indices[selection]
        components = components[selection]

    if indices.size < 2:
        return None

    return indices, components


def _select_kinematic_lines(
    basic_params,
    line,
):

    broad_params = basic_params.get(
        "broad",
        {},
    )

    narrow_params = basic_params.get(
        "narrow",
        {},
    )

    idx_broad = _get_line_indices(
        tuple(broad_params.get("lines", [])),
        line,
    )

    idx_narrow = _get_line_indices(
        tuple(narrow_params.get("lines", [])),
        line,
    )

    if len(idx_broad) < 2:
        return None

    if len(idx_narrow) != 1:
        return None

    idx_broad = np.asarray(
        idx_broad,
        dtype=np.int64,
    )

    idx_narrow = np.asarray(
        idx_narrow,
        dtype=np.int64,
    )

    components = np.asarray(
        broad_params["component"]
    )[idx_broad]

    return (
        idx_broad,
        idx_narrow,
        components,
    )


# ============================================================
# CLASSICAL WAVELENGTH GRID
# ============================================================

@jit
def _classical_wavelength_limits(
    centers,
    fwhm,
):

    """
    Calculate the integration limits independently
    for each object using all posterior realizations.

    Input:
        centers : (N_obj, N_samples, N_components)
        fwhm    : (N_obj, N_samples, N_components)

    Output:
        left  : (N_obj,)
        right : (N_obj,)
    """

    centers = centers.astype(jnp.float32)

    sigma = (
        fwhm.astype(jnp.float32)
        / FWHM_TO_SIGMA
    )

    left = jnp.min(
        centers - 3.0 * sigma,
        axis=(1, 2),
    )

    right = jnp.max(
        centers + 3.0 * sigma,
        axis=(1, 2),
    )

    return left, right


# ============================================================
# NUMERICAL FWHM
# ============================================================

def _row_fwhm(
    wave,
    model_row,
):

    """
    Measure FWHM using the nearest half-maximum
    crossings surrounding the global maximum.

    Preserves the original crossing definition.
    """

    n_wave = wave.shape[0]

    idxs = jnp.arange(
        n_wave - 1
    )

    i_peak = jnp.argmax(
        model_row
    )

    half = 0.5 * jnp.max(
        model_row
    )

    f_row = model_row - half

    signs = jnp.sign(
        f_row
    )

    cross_mask = (
        signs[:-1] * signs[1:]
    ) < 0

    left_idx = jnp.max(
        jnp.where(
            (idxs < i_peak) & cross_mask,
            idxs,
            -1,
        )
    )

    right_idx = jnp.min(
        jnp.where(
            (idxs >= i_peak) & cross_mask,
            idxs,
            n_wave,
        )
    )

    has_left = left_idx >= 0

    has_right = right_idx <= (
        n_wave - 2
    )

    def interp_at(k):

        # Prevent invalid indexing when no crossing
        # is available.
        k = jnp.clip(
            k,
            0,
            n_wave - 2,
        )

        x0 = wave[k]
        x1 = wave[k + 1]

        y0 = f_row[k]
        y1 = f_row[k + 1]

        t = -y0 / (
            y1 - y0 + 1e-30
        )

        return x0 + t * (
            x1 - x0
        )

    lam_left = jnp.where(
        has_left,
        interp_at(left_idx),
        jnp.nan,
    )

    lam_right = jnp.where(
        has_right,
        interp_at(right_idx),
        jnp.nan,
    )

    return lam_right - lam_left


# ============================================================
# CACHED CLASSICAL KERNEL
# ============================================================

@lru_cache(maxsize=64)
def _make_classical_evaluator(
    n_components,
    npix,
    full_cont_profile,
):

    """
    Build and cache a compiled classical evaluator.

    The object and sample axes are vectorized.

    Large reconstructed profiles remain internal
    to the compiled numerical operation.
    """

    gaussian_sum = GaussianSum(
        n_components
    )

    gaussian_sum_batched = vmap(
        gaussian_sum,
        in_axes=(None, 0),
    )

    fwhm_batched = vmap(
        _row_fwhm,
        in_axes=(None, 0),
    )

    def evaluate_one_object(
        amplitude,
        center,
        fwhm,
        cont_params,
        wave_left,
        wave_right,
        lambda_ref,
        C_KMS,
    ):

        amplitude = amplitude.astype(
            jnp.float32
        )

        center = center.astype(
            jnp.float32
        )

        sigma = (
            fwhm.astype(jnp.float32)
            / FWHM_TO_SIGMA
        )

        n_samples = amplitude.shape[0]

        # --------------------------------------------
        # Preserve the GaussianSum parameter ordering:
        #
        # [amp1, amp2, ..., mu1, mu2, ..., sigma1, ...]
        # --------------------------------------------

        line_params = jnp.stack(
            (
                amplitude,
                center,
                sigma,
            ),
            axis=1,
        ).reshape(
            n_samples,
            -1,
        )

        # --------------------------------------------
        # Independent wavelength grid for this object
        # --------------------------------------------

        wave = jnp.linspace(
            wave_left,
            wave_right,
            npix,
            dtype=jnp.float32,
        )

        # --------------------------------------------
        # Combined profile reconstruction
        # --------------------------------------------

        model_sum = gaussian_sum_batched(
            wave,
            line_params,
        ).astype(
            jnp.float32
        )

        # --------------------------------------------
        # Numerical FWHM
        # --------------------------------------------

        fwhm_A = fwhm_batched(
            wave,
            model_sum,
        )

        fwhm_kms = (
            fwhm_A / lambda_ref
        ) * C_KMS

        sigma_kms = (
            fwhm_kms / FWHM_TO_SIGMA
        )

        # --------------------------------------------
        # Integrated flux
        # --------------------------------------------

        flux = jnp.trapezoid(
            model_sum,
            wave,
            axis=-1,
        )

        # --------------------------------------------
        # Integrated equivalent width
        # --------------------------------------------

        if full_cont_profile is not None:

            continuum = full_cont_profile(
                wave,
                cont_params,
            )

            cont_safe = jnp.maximum(
                continuum,
                1e-30,
            )

            eqw = jnp.trapezoid(
                model_sum / cont_safe,
                wave,
                axis=-1,
            )

        else:

            eqw = jnp.zeros_like(
                flux
            )

        # Return compact numerical products only.
        return {
            "flux": flux[..., None],
            "sigma_kms": sigma_kms[..., None],
            "fwhm_kms": fwhm_kms[..., None],
            "eqw": eqw[..., None],
        }

    return jit(
        vmap(
            evaluate_one_object,
            in_axes=(
                0,      # amplitude
                0,      # center
                0,      # fwhm
                0,      # continuum parameters
                0,      # wave_left
                0,      # wave_right
                None,   # lambda_ref
                None,   # C_KMS
            ),
        )
    )


# ============================================================
# CACHED KINEMATIC KERNEL
# ============================================================

@lru_cache(maxsize=64)
def _make_kinematic_evaluator(
    full_cont_profile,
    limit_velocity,
    C_KMS,
):

    """
    Reuse combine_fast and compile the remaining
    numerical calculations together.
    """

    @jit
    def evaluate(
        amp_b,
        mu_b,
        fwhm_b,
        amp_n,
        mu_n,
        fwhm_n,
        cont_params,
    ):

        n_samples = amp_b.shape[0]

        params_broad = jnp.stack(
            (
                amp_b,
                mu_b,
                fwhm_b,
            ),
            axis=-1,
        ).reshape(
            n_samples,
            -1,
        )

        params_narrow = jnp.concatenate(
            (
                amp_n,
                mu_n,
                fwhm_n,
            ),
            axis=1,
        )

        fwhm_c, amp_c, mu_c = combine_fast(
            params_broad,
            params_narrow,
            limit_velocity=limit_velocity,
            C_KMS=C_KMS,
        )

        if fwhm_c.ndim == 1:

            fwhm_c = fwhm_c.reshape(-1, 1)
            amp_c = amp_c.reshape(-1, 1)
            mu_c = mu_c.reshape(-1, 1)

        fwhm_A = (
            fwhm_c / C_KMS
        ) * mu_c

        flux_c = calc_flux(
            amp_c,
            fwhm_A,
        )

        if full_cont_profile is not None:

            continuum = full_cont_profile(
                mu_c,
                cont_params,
            )

            eqw_c = (
                flux_c / continuum
            )

        else:

            eqw_c = jnp.zeros_like(
                flux_c
            )

        return {
            "flux": flux_c,
            "fwhm": fwhm_A,
            "fwhm_kms": fwhm_c,
            "center": mu_c,
            "amplitude": amp_c,
            "eqw": eqw_c,
        }

    return evaluate


# ============================================================
# MEMORY MANAGEMENT
# ============================================================

def _pad_axis(
    array,
    target_size,
    axis=0,
):

    """
    Pad a batch by repeating its last element.
    """

    actual_size = array.shape[axis]

    if actual_size == target_size:

        return array

    if actual_size == 0:

        raise ValueError(
            "Cannot pad an empty batch."
        )

    if actual_size > target_size:

        raise ValueError(
            "Batch exceeds target size."
        )

    last = jnp.take(
        array,
        jnp.array([actual_size - 1]),
        axis=axis,
    )

    padding = jnp.repeat(
        last,
        target_size - actual_size,
        axis=axis,
    )

    return jnp.concatenate(
        (array, padding),
        axis=axis,
    )


def _resolve_batch_size(
    batch_size,
    total_size,
):

    if total_size <= 0:

        raise ValueError(
            "Cannot process an empty batch."
        )

    if batch_size is None:

        return total_size

    batch_size = int(batch_size)

    if batch_size <= 0:

        raise ValueError(
            "Batch size must be positive."
        )

    return min(
        batch_size,
        total_size,
    )


def _synchronize(
    products,
    return_numpy,
):

    if return_numpy:

        return jax.device_get(
            products
        )

    return jax.block_until_ready(
        products
    )


# ============================================================
# MASTER COMBINE PROFILE
# ============================================================

class MasterCombineProfile:

    def __init__(
        self,
        LINES_TO_COMBINE=(
            "Halpha",
            "Hbeta",
            "MgII",
            "CIV",
        ),
        limit_velocity=150.0,
        C_KMS=DEFAULT_C_KMS,
        full_cont_profile=None,
        ucont_params=None,
        full_cont_profile_NONE=None,
        n_narrow=None,
        n_broad=None,
        classical_npix=50_000,
        classical_object_batch_size=2,
        classical_sample_batch_size=16,
        kinematic_batch_size=128,
        DEFAULT_lambda_ref=None,
    ):

        self.LINES_TO_COMBINE = tuple(
            LINES_TO_COMBINE
        )

        self.limit_velocity = (
            limit_velocity
        )

        self.C_KMS = C_KMS

        self.continuum_func = None

        self.ucont_params = (
            ucont_params
        )

        self.full_cont_profile = (
            full_cont_profile
        )

        self.full_cont_profile_NONE = (
            full_cont_profile_NONE
        )

        self.n_narrow = (
            0 if n_narrow is None
            else n_narrow
        )

        self.n_broad = (
            0 if n_broad is None
            else n_broad
        )

        self.classical_npix = int(
            classical_npix
        )

        if self.classical_npix < 2:

            raise ValueError(
                "classical_npix must be >= 2."
            )

        self.classical_object_batch_size = (
            classical_object_batch_size
        )

        self.classical_sample_batch_size = (
            classical_sample_batch_size
        )

        self.kinematic_batch_size = (
            kinematic_batch_size
        )

        self.DEFAULT_lambda_ref = (
            DEFAULT_LAMBDA_REF.copy()
            if DEFAULT_lambda_ref is None
            else dict(DEFAULT_lambda_ref)
        )

        self._kinematic_evaluator = (
            _make_kinematic_evaluator(
                self.full_cont_profile,
                self.limit_velocity,
                self.C_KMS,
            )
        )

    # ========================================================
    # COMBINATION REGISTRY
    # ========================================================

    def _classical_combinations(self):

        """
        Preserve the original combination ordering.
        """

        for line in self.LINES_TO_COMBINE:

            yield line, None

            if line == "MgII":

                for i in range(self.n_broad):

                    yield line, i + 1

    # ========================================================
    # CLASSICAL BATCH ENGINE
    # ========================================================

    def _evaluate_classical_batch(
        self,
        amplitude,
        center,
        fwhm,
        cont_params,
        lambda_ref,
        *,
        object_batch_size=None,
        sample_batch_size=None,
        return_numpy=True,
        pad_last_batch=True,
    ):

        """
        Evaluate classical products using independent
        object and posterior sample batching.

        All inputs have leading dimensions:

            (N_objects, N_samples, ...)
        """

        n_objects, n_samples, n_components = (
            amplitude.shape
        )

        if object_batch_size is None:

            object_batch_size = (
                self.classical_object_batch_size
            )

        if sample_batch_size is None:

            sample_batch_size = (
                self.classical_sample_batch_size
            )

        object_batch_size = _resolve_batch_size(
            object_batch_size,
            n_objects,
        )

        sample_batch_size = _resolve_batch_size(
            sample_batch_size,
            n_samples,
        )

        evaluator = _make_classical_evaluator(
            n_components,
            self.classical_npix,
            self.full_cont_profile_NONE,
        )

        concatenate = (
            np.concatenate
            if return_numpy
            else jnp.concatenate
        )

        all_objects = {
            key: []
            for key in CLASSICAL_NUMERIC_KEYS
        }

        for obj_start in range(
            0,
            n_objects,
            object_batch_size,
        ):

            obj_stop = min(
                obj_start + object_batch_size,
                n_objects,
            )

            actual_objects = (
                obj_stop - obj_start
            )

            amp_obj = jnp.asarray(
                amplitude[obj_start:obj_stop]
            )

            mu_obj = jnp.asarray(
                center[obj_start:obj_stop]
            )

            fwhm_obj = jnp.asarray(
                fwhm[obj_start:obj_stop]
            )

            cont_obj = jnp.asarray(
                cont_params[obj_start:obj_stop]
            )

            if pad_last_batch:

                amp_obj = _pad_axis(
                    amp_obj,
                    object_batch_size,
                )

                mu_obj = _pad_axis(
                    mu_obj,
                    object_batch_size,
                )

                fwhm_obj = _pad_axis(
                    fwhm_obj,
                    object_batch_size,
                )

                cont_obj = _pad_axis(
                    cont_obj,
                    object_batch_size,
                )

            # ----------------------------------------
            # IMPORTANT:
            #
            # Calculate wavelength limits from ALL
            # samples before dividing the sample axis.
            # ----------------------------------------

            left, right = (
                _classical_wavelength_limits(
                    mu_obj,
                    fwhm_obj,
                )
            )

            object_results = {
                key: []
                for key in CLASSICAL_NUMERIC_KEYS
            }

            for sample_start in range(
                0,
                n_samples,
                sample_batch_size,
            ):

                sample_stop = min(
                    sample_start + sample_batch_size,
                    n_samples,
                )

                actual_samples = (
                    sample_stop - sample_start
                )

                chunks = [
                    array[:, sample_start:sample_stop]
                    for array in (
                        amp_obj,
                        mu_obj,
                        fwhm_obj,
                        cont_obj,
                    )
                ]

                if pad_last_batch:

                    chunks = [
                        _pad_axis(
                            array,
                            sample_batch_size,
                            axis=1,
                        )
                        for array in chunks
                    ]

                products = evaluator(
                    *chunks,
                    left,
                    right,
                    lambda_ref,
                    self.C_KMS,
                )

                products = {
                    key: value[
                        :actual_objects,
                        :actual_samples,
                    ]
                    for key, value in products.items()
                }

                products = _synchronize(
                    products,
                    return_numpy,
                )

                for key in CLASSICAL_NUMERIC_KEYS:

                    object_results[key].append(
                        products[key]
                    )

                del products
                del chunks

            for key in CLASSICAL_NUMERIC_KEYS:

                all_objects[key].append(
                    concatenate(
                        object_results[key],
                        axis=1,
                    )
                )

            del object_results
            del amp_obj
            del mu_obj
            del fwhm_obj
            del cont_obj
            del left
            del right

        return {
            key: concatenate(
                values,
                axis=0,
            )
            for key, values in all_objects.items()
        }

    # ========================================================
    # KINEMATIC BATCH ENGINE
    # ========================================================

    def _evaluate_kinematic_batch(
        self,
        amp_b,
        mu_b,
        fwhm_b,
        amp_n,
        mu_n,
        fwhm_n,
        cont_params,
        *,
        batch_size=None,
        return_numpy=True,
        pad_last_batch=True,
    ):

        """
        Merge the object and sample axes, since the
        kinematic calculation operates independently
        on each parameter realization.
        """

        n_objects, n_samples = (
            amp_b.shape[:2]
        )

        n_total = n_objects * n_samples

        if batch_size is None:

            batch_size = (
                self.kinematic_batch_size
            )

        batch_size = _resolve_batch_size(
            batch_size,
            n_total,
        )

        inputs = [
            array.reshape(
                n_total,
                array.shape[-1],
            )
            for array in (
                amp_b,
                mu_b,
                fwhm_b,
                amp_n,
                mu_n,
                fwhm_n,
                cont_params,
            )
        ]

        results = {
            key: []
            for key in KINEMATIC_NUMERIC_KEYS
        }

        for start in range(
            0,
            n_total,
            batch_size,
        ):

            stop = min(
                start + batch_size,
                n_total,
            )

            actual_size = stop - start

            chunks = [
                jnp.asarray(
                    array[start:stop]
                )
                for array in inputs
            ]

            if pad_last_batch:

                chunks = [
                    _pad_axis(
                        array,
                        batch_size,
                    )
                    for array in chunks
                ]

            products = (
                self._kinematic_evaluator(
                    *chunks
                )
            )

            products = {
                key: value[:actual_size]
                for key, value in products.items()
            }

            products = _synchronize(
                products,
                return_numpy,
            )

            for key in KINEMATIC_NUMERIC_KEYS:

                results[key].append(
                    products[key]
                )

            del products
            del chunks

        concatenate = (
            np.concatenate
            if return_numpy
            else jnp.concatenate
        )

        out = {}

        for key, values in results.items():

            value = concatenate(
                values,
                axis=0,
            )

            out[key] = value.reshape(
                n_objects,
                n_samples,
                *value.shape[1:],
            )

        return out

    # ========================================================
    # PARALLEL CLASSICAL COMBINATION
    # ========================================================

    def combine_classical_parallel(
        self,
        basic_params,
        line,
        full_cont_params,
        ncomp=None,
        *,
        object_batch_size=None,
        sample_batch_size=None,
        return_numpy=True,
    ):

        """
        Parameters in basic_params must have shape:

            (N_objects, N_samples, N_lines)

        Line names and components remain static.
        """

        selection = _select_classical_lines(
            basic_params,
            line,
            ncomp=ncomp,
        )

        if selection is None:

            return None

        indices, components = selection

        broad = basic_params["broad"]

        amplitude = broad[
            "amplitude"
        ][..., indices]

        center = broad[
            "center"
        ][..., indices]

        fwhm = broad[
            "fwhm"
        ][..., indices]

        products = (
            self._evaluate_classical_batch(
                amplitude=amplitude,
                center=center,
                fwhm=fwhm,
                cont_params=full_cont_params,
                lambda_ref=self.DEFAULT_lambda_ref[line],
                object_batch_size=object_batch_size,
                sample_batch_size=sample_batch_size,
                return_numpy=return_numpy,
            )
        )

        products["component"] = (
            components.copy()
        )

        return products

    # ========================================================
    # PARALLEL KINEMATIC COMBINATION
    # ========================================================

    def combine_kinematic_parallel(
        self,
        basic_params,
        line,
        full_cont_params,
        *,
        batch_size=None,
        return_numpy=True,
    ):

        selection = _select_kinematic_lines(
            basic_params,
            line,
        )

        if selection is None:

            return None

        idx_broad, idx_narrow, components = (
            selection
        )

        broad = basic_params["broad"]

        narrow = basic_params["narrow"]

        products = (
            self._evaluate_kinematic_batch(
                amp_b=broad["amplitude"][..., idx_broad],
                mu_b=broad["center"][..., idx_broad],
                fwhm_b=broad["fwhm_kms"][..., idx_broad],
                amp_n=narrow["amplitude"][..., idx_narrow],
                mu_n=narrow["center"][..., idx_narrow],
                fwhm_n=narrow["fwhm_kms"][..., idx_narrow],
                cont_params=full_cont_params,
                batch_size=batch_size,
                return_numpy=return_numpy,
            )
        )

        products["component"] = (
            components.copy()
        )

        return products

    # ========================================================
    # OBJECT DICTIONARY ORGANIZATION
    # ========================================================

    @staticmethod
    def _split_combined_products(
        combined,
        n_objects,
        numeric_keys,
    ):

        """
        Restore the original list of line/product
        tuples independently for every object.
        """

        output = [
            []
            for _ in range(n_objects)
        ]

        for line, products in combined:

            for i in range(n_objects):

                local = {}

                for key, value in products.items():

                    if key in numeric_keys:

                        local[key] = value[i]

                        if isinstance(
                            local[key],
                            np.ndarray,
                        ):

                            local[key] = (
                                local[key].copy()
                            )

                    elif isinstance(
                        value,
                        np.ndarray,
                    ):

                        local[key] = value.copy()

                    else:

                        local[key] = value

                output[i].append(
                    (line, local)
                )

        return output

    # ========================================================
    # ALL PARALLEL PRODUCTS
    # ========================================================

    def combine_both_parallel(
        self,
        basic_params,
        distances,
        full_cont_params,
        *,
        classical_object_batch_size=None,
        classical_sample_batch_size=None,
        kinematic_batch_size=None,
        return_numpy=True,
    ):

        """
        Compute combined products for multiple objects.

        Parameters
        ----------
        basic_params:
            Batched basic products. Numerical arrays
            have shape (N_objects, N_samples, N_lines).

        full_cont_params:
            Shape (N_objects, N_samples, N_cont_params).

        Returns
        -------
        list[dict]
            One combined-product dictionary per object.
        """

        if full_cont_params.ndim != 3:

            raise ValueError(
                "full_cont_params must have shape "
                "(N_objects, N_samples, N_cont_params)."
            )

        n_objects = full_cont_params.shape[0]

        output = [
            {}
            for _ in range(n_objects)
        ]

        # --------------------------------------------
        # Kinematic combinations
        # --------------------------------------------

        if self.n_narrow == 1 and self.n_broad >= 2:

            combined_kinematic = []

            for line in self.LINES_TO_COMBINE:

                result = (
                    self.combine_kinematic_parallel(
                        basic_params=basic_params,
                        line=line,
                        full_cont_params=full_cont_params,
                        batch_size=kinematic_batch_size,
                        return_numpy=return_numpy,
                    )
                )

                if result is not None:

                    combined_kinematic.append(
                        (line, result)
                    )

            split = self._split_combined_products(
                combined_kinematic,
                n_objects,
                KINEMATIC_NUMERIC_KEYS,
            )

            for i, products in enumerate(split):

                if products:

                    output[i][
                        "basic_params_combined_kinematic"
                    ] = concat_dicts_combine(
                        products
                    )

            del combined_kinematic
            del split

        # --------------------------------------------
        # Classical combinations
        # --------------------------------------------

        if self.n_broad >= 2:

            combined_classical = []

            for line, ncomp in (
                self._classical_combinations()
            ):

                result = (
                    self.combine_classical_parallel(
                        basic_params=basic_params,
                        line=line,
                        full_cont_params=full_cont_params,
                        ncomp=ncomp,
                        object_batch_size=(
                            classical_object_batch_size
                        ),
                        sample_batch_size=(
                            classical_sample_batch_size
                        ),
                        return_numpy=return_numpy,
                    )
                )

                if result is not None:

                    combined_classical.append(
                        (line, result)
                    )

            split = self._split_combined_products(
                combined_classical,
                n_objects,
                CLASSICAL_NUMERIC_KEYS,
            )

            for i, products in enumerate(split):

                if products:

                    output[i][
                        "basic_params_combined_classical"
                    ] = concat_dicts_combine(
                        products
                    )

            del combined_classical
            del split

        return output

    # ========================================================
    # BACKWARD-COMPATIBLE SINGLE-OBJECT METHODS
    # ========================================================

    @staticmethod
    def _add_object_axis(
        basic_params,
    ):

        numeric_keys = {
            "flux",
            "fwhm",
            "fwhm_kms",
            "center",
            "amplitude",
            "eqw",
        }

        return {
            region: {
                key: (
                    value[None, ...]
                    if key in numeric_keys
                    else value
                )
                for key, value in products.items()
            }
            for region, products in basic_params.items()
        }

    def combine_both(
        self,
        basic_params,
        distances,
        full_cont_params,
    ):

        basic_batch = self._add_object_axis(
            basic_params
        )

        cont_batch = jnp.asarray(
            full_cont_params
        )[None, ...]

        products = self.combine_both_parallel(
            basic_params=basic_batch,
            distances=distances,
            full_cont_params=cont_batch,
            classical_object_batch_size=1,
            return_numpy=True,
        )

        return products[0]

    def combine_classical_all(
        self,
        basic_params,
        distances,
        full_cont_params,
    ):

        basic_batch = self._add_object_axis(
            basic_params
        )

        cont_batch = jnp.asarray(
            full_cont_params
        )[None, ...]

        out = []

        for line, ncomp in (
            self._classical_combinations()
        ):

            products = self.combine_classical_parallel(
                basic_params=basic_batch,
                line=line,
                full_cont_params=cont_batch,
                ncomp=ncomp,
                object_batch_size=1,
            )

            if products is not None:

                local = {
                    key: (
                        value[0]
                        if key in CLASSICAL_NUMERIC_KEYS
                        else value
                    )
                    for key, value in products.items()
                }

                out.append(
                    (line, local)
                )

        return out

    def combine_kinematic_all(
        self,
        basic_params,
        distances,
        full_cont_params,
    ):

        basic_batch = self._add_object_axis(
            basic_params
        )

        cont_batch = jnp.asarray(
            full_cont_params
        )[None, ...]

        out = []

        for line in self.LINES_TO_COMBINE:

            products = self.combine_kinematic_parallel(
                basic_params=basic_batch,
                line=line,
                full_cont_params=cont_batch,
            )

            if products is not None:

                local = {
                    key: (
                        value[0]
                        if key in KINEMATIC_NUMERIC_KEYS
                        else value
                    )
                    for key, value in products.items()
                }

                out.append(
                    (line, local)
                )

        return out


# ============================================================
# BACKWARD-COMPATIBLE STANDALONE FUNCTIONS
# ============================================================

def combine_classical(
    basic_params,
    line,
    distances=0,
    full_cont_profile=None,
    full_cont_params=None,
    C_KMS=DEFAULT_C_KMS,
    DEFAULT_lambda_ref=None,
    ncomp=None,
    *,
    npix=50_000,
    sample_batch_size=16,
):

    engine = MasterCombineProfile(
        C_KMS=C_KMS,
        full_cont_profile_NONE=full_cont_profile,
        classical_npix=npix,
        classical_sample_batch_size=sample_batch_size,
        DEFAULT_lambda_ref=DEFAULT_lambda_ref,
    )

    selection = _select_classical_lines(
        basic_params,
        line,
        ncomp=ncomp,
    )

    if selection is None:

        return None

    basic_batch = engine._add_object_axis(
        basic_params
    )

    if full_cont_params is None:

        n_samples = basic_params[
            "broad"
        ]["amplitude"].shape[0]

        full_cont_params = jnp.zeros(
            (n_samples, 0)
        )

    cont_batch = jnp.asarray(
        full_cont_params
    )[None, ...]

    products = engine.combine_classical_parallel(
        basic_params=basic_batch,
        line=line,
        full_cont_params=cont_batch,
        ncomp=ncomp,
        object_batch_size=1,
    )

    return {
        key: (
            value[0]
            if key in CLASSICAL_NUMERIC_KEYS
            else value
        )
        for key, value in products.items()
    }


def combine_kinematic(
    basic_params,
    line,
    limit_velocity,
    C_KMS,
    full_cont_profile=None,
    full_cont_params=None,
    distances=0,
    ucont_params=None,
    *,
    batch_size=128,
):

    engine = MasterCombineProfile(
        limit_velocity=limit_velocity,
        C_KMS=C_KMS,
        full_cont_profile=full_cont_profile,
        ucont_params=ucont_params,
        kinematic_batch_size=batch_size,
    )

    selection = _select_kinematic_lines(
        basic_params,
        line,
    )

    if selection is None:

        return None

    basic_batch = engine._add_object_axis(
        basic_params
    )

    if full_cont_params is None:

        n_samples = basic_params[
            "broad"
        ]["amplitude"].shape[0]

        full_cont_params = jnp.zeros(
            (n_samples, 0)
        )

    cont_batch = jnp.asarray(
        full_cont_params
    )[None, ...]

    products = engine.combine_kinematic_parallel(
        basic_params=basic_batch,
        line=line,
        full_cont_params=cont_batch,
    )

    return {
        key: (
            value[0]
            if key in KINEMATIC_NUMERIC_KEYS
            else value
        )
        for key, value in products.items()
    }