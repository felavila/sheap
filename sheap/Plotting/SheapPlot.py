"""This module handles ?."""

__author__ = 'felavila'
__all__ = ["SheapPlot",]

from typing import Optional, List, Any
from dataclasses import dataclass
import jax.numpy as jnp
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from jax import jit
import numpy as np 
import matplotlib.colors as mcolors

from sheap.Profiles.Utils import make_fused_profiles
from sheap.Utils.Constants import DEFAULT_C_KMS

# Default rest-frame regions. Optical intervals follow the SHEAP air convention.
QSO_REGIONS = {
    r"Ly$\alpha$ + N V": (1150, 1300),
    r"Si IV + O IV]": (1350, 1450),
    r"C IV + He II": (1450, 1700),
    r"C III]": (1800, 2000),
    r"Mg II": (2650, 2900),
    r"H$\beta$ + [O III]": (4800, 5100),
    r"H$\alpha$ + [N II] + [S II]": (6500, 6800),
}

# UV rest wavelengths are vacuum; optical wavelengths are air.
_QSO_MARKERS = [
    (r"Ly$\alpha$", 1215.67), ("N V", 1240.0),
    ("Si IV + O IV]", 1400.0), ("C IV", 1549.0),
    ("He II 1640", 1640.0), ("C III]", 1908.7),
    ("Mg II", 2798.0), ("[O II]", 3727.0),
    (r"H$\delta$", 4101.7), (r"H$\gamma$", 4340.5),
    ("He II 4686", 4685.7), (r"H$\beta$", 4861.3),
    ("[O III] 4959", 4958.9), ("[O III] 5007", 5006.8),
    ("[O I] 6300", 6300.3), ("[N II] 6548", 6548.1),
    (r"H$\alpha$", 6562.8), ("[N II] 6583", 6583.5),
    ("[S II] 6716", 6716.4), ("[S II] 6731", 6730.8),
]


def _sheap_air_to_vacuum(wave):
    wave = np.asarray(wave, dtype=float)
    s2 = (1e4 / wave) ** 2
    n = 1.0 + 8.34254e-5 + 2.406147e-2 / (130.0 - s2) + 1.5998e-4 / (38.9 - s2)
    return wave * n


def _sheap_vacuum_to_air(wave):
    wave = np.asarray(wave, dtype=float)
    air = wave.copy()
    for _ in range(5):
        air *= wave / _sheap_air_to_vacuum(air)
    return air


def _sheap_qso_lines(line_frame):
    """Return wavelength markers in requested convention (UV < 2000 stays vacuum)."""
    result = []
    for name, wavelength in _QSO_MARKERS:
        if line_frame == "vacuum" and wavelength >= 3000:
            wavelength = float(_sheap_air_to_vacuum(wavelength))
        elif line_frame == "air" and 2000 <= wavelength < 3000:
            wavelength = float(_sheap_vacuum_to_air(wavelength))
        result.append((name, wavelength))
    return result



class SheapPlot:
    def __init__(
        self,
        sheap: Optional["Sheapectral"] = None,
        fit_result: Optional["FitResult"] = None,
        spectra: Optional[jnp.ndarray] = None,
    ):
        """
        Initialize SheapPlot using:
          - a full Sheapectral object (preferred), or
          - a FitResult + spectra.
        """
        if sheap is not None:
            self._from_sheap(sheap)
        elif fit_result is not None and spectra is not None:
            self._from_fit_result(fit_result, spectra)
        else:
            raise ValueError("Provide either `sheap` or (`fit_result` + `spectra`).")

    def _from_sheap(self, sheap):
        self.spec = sheap.spectra
        #self.max_flux = sheap.max_flux
        self.result = sheap.result  # keep reference if needed

        result = sheap.result  # for convenience

        self.params = result.params
        self.scale = result.scale
        self.uncertainty_params = result.uncertainty_params
        self.profile_params_index_list = result.profile_params_index_list
        
        self.profile_names = result.profile_names
        self.region_list = result.region_list
        self.xlim = result.outer_limits
        self.mask = result.mask
        self.names = sheap.names
        self.model_keywords = result.model_keywords or {}
        self.z = sheap.z
        self.snr = sheap.snr
        self.chi2_red = result.chi2_red
        self.model = sheap.spectral_model.numpy_model
        self.intrinsic_model = sheap.spectral_model.numpy_intrinsic_model
        self.absorption_model = sheap.spectral_model.numpy_absorption_model
        self.profile_functions = [i.numpy_model for i in sheap.spectral_model.sub_funcs]
        self.profile_param_names = [i.param_names for i in sheap.spectral_model.sub_funcs]
        #self.profile_functions = [i.numpy_model for i in sheap.spectral_model.sub_funcs]
        
    def _from_fit_result(self, result, spectra):
        self.spec = spectra
        self.scale = jnp.nanmax(spectra[:, 1, :], axis=1)
        self.params = result.params
        self.uncertainty_params = result.uncertainty_params
        self.profile_params_index_list = result.profile_params_index_list
        self.profile_functions = result.profile_functions
        self.profile_names = result.profile_names
        self.region_list = result.region_list
        self.xlim = result.outer_limits
        self.mask = result.mask
        self.names = [str(i) for i in range(self.params.shape[0])]
        self.model_keywords = result.model_keywords or {}
        self.z = result.z
        #self.snr = result.snr
        self.chi2_red = result.chi2_red
        #self.fe_mode = self.model_keywords.get("fe_mode")
        #self.model = make_fused_profiles(self.profile_functions)

    def plot(self, n, save=None, add_lines_name=False, residual=True,params=None,add_xline=None,
             flux_unit=r"$\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$",add_legend=True,add_extra=True, **kwargs):
        """Plot spectrum, model components, and residuals for a given index `n`."""
        # TODO is time to update this.
        
        # if not isinstance(n,int):
        #     n = np.random.randint(0,self.spec.shape[0]) 
        #default_colors = list(plt.rcParams['axes.prop_cycle'].by_key()['color'])
        #filtered_colors = [c for c in default_colors if c not in ['black', 'red', 'grey', '#7f7f7f',"blue","green"]] * 50

        ylim = kwargs.get("ylim", [0,self.scale[n]])
        xlim = kwargs.get("xlim", self.xlim)

        x_axis, y_axis, yerr = self.spec[n, :]

        params = params if params is not None else self.params[n]
        mask = self.mask[n]
        fit_y = self.model(x_axis, params)

        if residual:
            fig, (ax1, ax2) = plt.subplots(2,1,sharex=True,figsize=(30, 8),gridspec_kw={'height_ratios': [2, 1], 'hspace': 0.1},)
        else:
            fig, ax1 = plt.subplots(1, 1, sharex=True, figsize=(30, 8))

        trans = mtransforms.blended_transform_factory(ax1.transData, ax1.transAxes)
        
        colors_by_region = {"model":"#d62728","broad":"#0f6fb4","narrow":"#559e46","outflow":"#bcbd22","winds":"#17becf","fe":"#8f220c","host":"#9467bd",
                            "continuum":"#F77A066C","data":"#1B1B1B","balmer":"#2C2424","bal":"#803939"}
        component_ls = {1: "-",2: "--",3: "-.",4: ":", 5: (0, (5, 5)), 6: (0, (3, 5, 1, 5)), 7: (0, (1, 5))}
        cont_counter = 1 
        cont_names = {"balmercontinuum":"Balmer Cont.","balmerhighorder":"Higher-order Balmer"}
        for i, (profile_name, profile_func, region, idxs) in enumerate(zip(self.profile_names,self.profile_functions,self.region_list,self.profile_params_index_list,)):
            #print(profile_name, profile_func, region, idxs)
            values = params[idxs]
            #print(profile_name)
            #profile_func = profile_func.numpy_model
            if region.region == "continuum" or region.region=="balmer":
                #print(region.line_name)
                component_y = profile_func(x_axis, values)
                line_name = cont_names.get(region.line_name,"Cont.")
                #region.line_name
                #print(region)
                ax1.plot(x_axis, component_y, zorder=3, label = line_name, color= colors_by_region["continuum"],ls = component_ls[cont_counter],lw=4)
                cont_counter += 1
            
            elif "Fe" in profile_name or "fe" in region.region.lower() or region.region == "fe":
                component_y = profile_func(x_axis, values)
                ax1.plot(x_axis, component_y, ls=component_ls[1], zorder=3, color=colors_by_region[region.region.lower()],label="Fe II", linewidth=3)
            
            elif "host" in region.region.lower():
                component_y = profile_func(x_axis, values)
                ax1.plot(x_axis, component_y, ls=component_ls[1], zorder=3, color=colors_by_region["host"],label="Host", linewidth=3)
            elif "bal" in region.region.lower():
                component_y = self.intrinsic_model(x_axis, params)
                ax1.plot(x_axis, component_y, ls=component_ls[1], zorder=3, color=colors_by_region["bal"],label="Bal", linewidth=3)
            
            else:
                component_y = profile_func(x_axis, values)
                label = region.region.capitalize()
                #print(region.component)
                zorder = 0
                if region.component>1:
                    label = f"{region.region.capitalize()} {region.component}"
                if "broad" == region.region:
                    zorder = 10
                ax1.plot(x_axis, component_y, ls=component_ls[region.component], zorder=zorder, color=colors_by_region[region.region], label=label, linewidth=3)
                #ax1.axvline(values[1], ls="--", linewidth=1, color="k")
                if add_lines_name and isinstance(region.region_lines,list):
                    idx_shift = np.where("vshift_kms" == np.array(self.profile_param_names[i]))[0]
                    #print(idx_shift)
                    centers = np.array(region.center) *(1+values[*idx_shift]/DEFAULT_C_KMS)#This is only true for gaussian
                    
                    for ii,c in enumerate(centers):
                        #ax1.axvline(c)
                        if min(xlim) < c < max(xlim):
                            #print(f"- {region.region_lines[ii]}_{region.region}_{region.component}".replace("_", " "),c)
                            label = f"- {region.region_lines[ii]}_{region.region}_{region.component}".replace("_", " ")
                            ypos = 0.25 if "broad" in label else 0.75
                            ax1.text(c,ypos, label,
                            transform=trans,
                            rotation=90,
                            fontsize=20,
                            zorder=10,
                            ha = "center")
                elif add_lines_name and min(xlim) < values[1] < max(xlim):
                    label = f"- {region.line_name}_{region.region}_{region.component}".replace(
                        "_", " "
                    )
                    ypos = 0.25 if "broad" in label else 0.75
                    ax1.text(
                        values[1],
                        ypos,
                        label,
                        transform=trans,
                        rotation=90,
                        fontsize=20,
                        zorder=10,
                        ha = "center"
                    )

        ax1.plot(x_axis, fit_y, linewidth=3, zorder=2, color=colors_by_region["model"],label="Model")#
        ax1.errorbar(x_axis, y_axis, yerr=yerr, ecolor=mcolors.to_rgba("dimgray", alpha=0.4), color=colors_by_region["data"], zorder=1,label="Obs.")
        ax1.fill_between(x_axis, *ylim, where=mask, color="grey", alpha=0.3, zorder=10)
        if  add_xline:
            if isinstance(add_xline,(float,int)):
                add_xline = [add_xline]
            for KK in  add_xline:
                ax1.axvline(KK,c='#A020F0',linewidth=3)
        ax1.set_ylabel(f"Flux [{flux_unit}]", fontsize=25)
        ax1.set_ylim(ylim)
        ax1.set_xlim(xlim)
        
        if add_extra:
            x0, y0 = 0.5, 1.21
            
            def fmt_num(value, ndigits=4):
                """Format number with up to ndigits decimals, removing trailing zeros."""
                return f"{float(value):.{ndigits}f}".rstrip("0").rstrip(".")
            if len(str(self.names[n]))>45:
                x0 -=  0.1
            name_line = f"ID {self.names[n]} ({n})"

            values_line = (
                f"z = {fmt_num(self.z[n])}   "
                f"SNR = {fmt_num(self.snr[n])}   "
                f"$\\chi_{{\\rm red}}$ = {fmt_num(self.chi2_red[n])}"
            )

            ax1.text(
                x0, y0,
                name_line + "\n" + values_line,
                fontsize=25,
                transform=ax1.transAxes,
                ha="left",
                va="top",
            )
        # else:
        #     ax1.text(
        #     0.75,
        #     1.0,
        #     f"ID {self.names[n]} ({n}) \n z = {self.z[n]}",
        #     fontsize=25,
        #     transform=ax1.transAxes,
        #     ha='left',
        #     va='bottom',
        # )
        #font_legend =
        ax1.tick_params(axis='both', labelsize=25)
        ax1.yaxis.offsetText.set_fontsize(25)
        if add_legend:
            handles, labels = ax1.get_legend_handles_labels()
            unique = {}
            for h, l in zip(handles, labels):
                if l not in unique:
                    unique[l] = h

            ax1.legend(handles=list(unique.values()),labels=list(unique.keys()),fontsize=25,
                markerscale=0.8,labelspacing=0.5,frameon=False,ncol=3,columnspacing=1.5,handletextpad=0.4,)
        if residual:
            residuals = (fit_y - y_axis) / yerr
            residuals = np.where(mask,0,residuals)
            #residuals.at[mask].set(0.0)
            ax2.axhline(0, ls="--", linewidth=5, color="black")
            ax2.scatter(x_axis, residuals, alpha=0.9, zorder=10,c="#4C72B0")
            for sigma in [1, 2, 3]:
                ax2.axhline(sigma, ls=":", lw=1.2,
                            color="gray", alpha=0.5)
                ax2.axhline(-sigma, ls=":", lw=1.2,
                            color="gray", alpha=0.5)

            ax2.set_ylabel(r"Residuals [$\sigma$]", fontsize=25)
            ax2.set_xlabel("Rest wavelength [Å]", fontsize=25)
            ax2.tick_params(axis='both', labelsize=25, pad=10)
            ax2.set_ylim(-5,5)
        else:
            ax1.set_xlabel("Rest wavelength [Å]", fontsize=25)

        if save:
            plt.savefig(save, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    def plot_regions(self,n,regions=None, xlim=None, ylim=None, params=None, max_cols=3, figsize=None,
        local_lower_percentile=1, local_upper_percentile=99.8, residual_ylim=(-5, 5),
        show_lines=True, line_frame="air", show_components=True, show_errors=True, add_legend=True,
        add_extra=True, flux_unit=r"$\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$",save=None, dpi=200,show=True,):
        """
        Plot the full spectrum and selected rest-frame regions, each with its
        own component decomposition and normalized residual panel.

        Parameters
        ----------
        n : int
            Spectrum index.
        regions : None, list[str], or dict[str, (float, float)]
            None selects all default QSO_REGIONS overlapping this spectrum.
            A list selects named default regions; a dict defines custom regions.
        xlim, ylim : (float, float) or None
            Overview axis limits. Defaults to model limits / data percentiles.
        params : array-like or None
            Override best-fit parameters for spectrum `n`.
        max_cols : int
            Maximum number of zoom regions per row.
        local_lower_percentile, local_upper_percentile : float
            Local flux scaling percentiles from unmasked data and best-fit model.
        residual_ylim : (float, float) or None
            Bounds of residual subplots; None chooses symmetric limits automatically.
        show_lines : bool
            Label QSO line wavelengths on zoom panels.
        line_frame : {'air', 'vacuum'}
            Convention for line markers. Optical positions are defined in air;
            wavelengths below 2000 A are retained in vacuum for 'air'.
        save : str, pathlib.Path, or None
            Save the figure here, if supplied.
        show : bool
            Display the figure. When False, return axes for customization.

        Returns
        -------
        fig, axes : Figure, dict
            axes = {'overview': Axes, 'regions': {name: (flux_ax, residual_ax)}}.
            Figure stays open when show=True or when save is None.
        """
        from math import ceil

        if max_cols < 1:
            raise ValueError("max_cols must be at least 1.")
        if line_frame not in ("air", "vacuum"):
            raise ValueError("line_frame must be 'air' or 'vacuum'.")
        if not (0 <= local_lower_percentile < local_upper_percentile <= 100):
            raise ValueError("Expected 0 <= lower percentile < upper percentile <= 100.")

        wave, flux, sigma = (np.asarray(a, dtype=float).reshape(-1) for a in self.spec[n, :])
        if not (wave.size == flux.size == sigma.size):
            raise ValueError("Wavelength, flux and error arrays differ in length.")

        fit_mask = np.asarray(self.mask[n], dtype=bool).reshape(-1)
        if fit_mask.size != wave.size:
            raise ValueError("Fit mask and spectrum have different lengths.")

        p = np.asarray(self.params[n] if params is None else params, dtype=float)
        if p.ndim != 1:
            raise ValueError("params must be a 1-D parameter vector.")

        if xlim is None:
            xlim = getattr(self, "xlim", None)
            if xlim is None:
                finite_wave = wave[np.isfinite(wave)]
                if not finite_wave.size:
                    raise ValueError("No finite wavelength values.")
                xlim = (finite_wave.min(), finite_wave.max())
        xlim = tuple(map(float, xlim))
        if len(xlim) != 2 or not xlim[0] < xlim[1]:
            raise ValueError("xlim must be an increasing (min, max) pair.")

        # Region definitions in rest-frame Angstroms.
        if regions is None:
            requested_regions = dict(QSO_REGIONS)
        elif isinstance(regions, dict):
            requested_regions = dict(regions)
        else:
            if isinstance(regions, str):
                regions = [regions]
            unknown = [name for name in regions if name not in QSO_REGIONS]
            if unknown:
                raise ValueError(
                    f"Unknown QSO regions: {unknown}. "
                    f"Available: {list(QSO_REGIONS)}"
                )
            requested_regions = {name: QSO_REGIONS[name] for name in regions}

        finite_data = np.isfinite(wave) & np.isfinite(flux)
        visible_regions = []
        for name, bounds in requested_regions.items():
            low, high = tuple(map(float, bounds))
            if low >= high:
                raise ValueError(f"Invalid wavelength limits for region {name!r}.")
            low, high = max(low, xlim[0]), min(high, xlim[1])
            coverage = finite_data & (wave >= low) & (wave <= high)
            if low < high and np.any(coverage):
                visible_regions.append((str(name), low, high))

        if not visible_regions:
            raise ValueError("None of the requested regions overlap valid spectral data.")

        # Evaluate the full model once; reuse its component arrays in every zoom.
        model_function = getattr(self, "model", None)
        fit = (
            np.asarray(model_function(wave, p), dtype=float).reshape(-1)
            if callable(model_function)
            else None
        )

        colors_by_region = {
            "model": "#d62728", "broad": "#0f6fb4", "narrow": "#559e46",
            "outflow": "#bcbd22", "winds": "#17becf", "fe": "#8f220c",
            "host": "#9467bd", "continuum": "#F77A06", "balmer": "#803939",
            "data": "#1B1B1B",
        }
        component_ls = {
            1: "-", 2: "--", 3: "-.", 4: ":",
            5: (0, (5, 5)), 6: (0, (3, 5, 1, 5)), 7: (0, (1, 5)),
        }
        cont_names = {
            "balmercontinuum": "Balmer Cont.",
            "balmerhighorder": "Higher-order Balmer",
        }

        component_curves = []
        cont_counter = 0
        # Also collect component fluxes when self.model is not available
        # (the FitResult + spectra initializer does not populate self.model).
        for profile_name, profile_func, region, idxs in zip(
            self.profile_names, self.profile_functions,
            self.region_list, self.profile_params_index_list,
        ):
            func = getattr(profile_func, "numpy_model", profile_func)
            values = p[np.asarray(idxs, dtype=int)]
            component = np.asarray(func(wave, values), dtype=float)
            component = np.broadcast_to(component, wave.shape)
            kind = str(getattr(region, "region", "")).lower()
            component_num = int(getattr(region, "component", 1) or 1)
            line_name = str(getattr(region, "line_name", ""))

            if kind in ("continuum", "balmer"):
                cont_counter += 1
                label = cont_names.get(line_name, "Continuum" if kind == "continuum" else "Balmer")
                color = colors_by_region["continuum"]
                linestyle = component_ls.get(cont_counter, "-")
                linewidth = 1.7
            elif "fe" in kind or "fe" in str(profile_name).lower():
                label, color, linestyle, linewidth = "Fe II/III", colors_by_region["fe"], "-", 1.7
            elif "host" in kind:
                label, color, linestyle, linewidth = "Host", colors_by_region["host"], "-", 1.7
            else:
                label = kind.capitalize() or "Component"
                if component_num > 1:
                    label += f" {component_num}"
                color = colors_by_region.get(kind, "#7f7f7f")
                linestyle = component_ls.get(component_num, "-")
                linewidth = 1.5

            component_curves.append((component, label, color, linestyle, linewidth))

        if fit is None:
            fit = np.sum([curve[0] for curve in component_curves], axis=0)
        if fit.shape != wave.shape:
            raise ValueError("Best-fit model shape does not match wavelength grid.")

        # np.nan on ignored pixels: masked regions must not appear as 0-sigma residuals.
        valid_residual = (
            ~fit_mask & np.isfinite(wave) & np.isfinite(flux)
            & np.isfinite(fit) & np.isfinite(sigma) & (sigma > 0)
        )
        residuals = np.full(wave.shape, np.nan, dtype=float)
        residuals[valid_residual] = (
            fit[valid_residual] - flux[valid_residual]
        ) / sigma[valid_residual]

        def masked_shading(ax, selection):
            ax.fill_between(
                wave[selection], 0, 1, where=fit_mask[selection],
                transform=ax.get_xaxis_transform(), color="0.65",
                alpha=0.22, step="mid", zorder=0,
            )

        def local_flux_limits(selection):
            good = selection & ~fit_mask & finite_data
            samples = np.concatenate((flux[good], fit[good & np.isfinite(fit)]))
            samples = samples[np.isfinite(samples)]
            if not samples.size:
                return None
            low, high = np.percentile(
                samples, [local_lower_percentile, local_upper_percentile]
            )
            extent = (high - low) if high > low else max(abs(high), 1.0)
            return low - 0.10 * extent, high + 0.14 * extent

        n_regions = len(visible_regions)
        ncols = min(max_cols, n_regions)
        nrows = ceil(n_regions / ncols)
        if figsize is None:
            figsize = (max(12.0, 6.2 * ncols), 4.2 + 4.1 * nrows)

        fig = plt.figure(figsize=figsize, layout="constrained")
        gs = fig.add_gridspec(
            nrows + 1, ncols,
            height_ratios=[1.0] * nrows + [1.10],
            hspace=0.24, wspace=0.12,
        )
        overview = fig.add_subplot(gs[-1, :])
        overview.plot(wave, flux, color=colors_by_region["data"],
                      lw=0.7, alpha=0.8, label="Obs.", rasterized=True)
        overview.plot(wave, fit, color=colors_by_region["model"],
                      lw=1.6, label="Model")
        masked_shading(overview, np.isfinite(wave))
        overview.set_xlim(xlim)

        if ylim is None:
            overview_selection = (
                (wave >= xlim[0]) & (wave <= xlim[1]) & finite_data & ~fit_mask
            )
            samples = flux[overview_selection]
            if samples.size:
                low, high = np.percentile(samples, [1, 99.8])
                extent = (high - low) if high > low else max(abs(high), 1.0)
                ylim = (low - 0.10 * extent, high + 0.12 * extent)
        if ylim is not None:
            overview.set_ylim(ylim)

        region_palette = plt.get_cmap("tab10")
        for i, (name, low, high) in enumerate(visible_regions):
            color = region_palette(i % 10)
            overview.axvspan(low, high, color=color, alpha=0.12, zorder=-1)
            overview.text(
                (low + high) / 2, 0.84, name,
                transform=overview.get_xaxis_transform(), ha="center", va="top",
                fontsize=9, color=color,
            )

        overview.set_xlabel("Rest wavelength [Å]")
        overview.set_ylabel(f"Flux [{flux_unit}]")
        overview.grid(alpha=0.12)
        if add_extra:
            info = [f"ID {self.names[n]} ({n})"]
            for label, attr in (("z", "z"), ("SNR", "snr"), (r"$\chi^2_{\rm red}$", "chi2_red")):
                values = getattr(self, attr, None)
                if values is None:
                    continue
                try:
                    number = float(np.asarray(values)[n])
                except (TypeError, ValueError, IndexError):
                    continue
                if np.isfinite(number):
                    info.append(f"{label} = {number:.4g}")
            overview.set_title("    ".join(info), fontsize=12, loc="left")

        axes_by_region = {}
        legend_handles = {}
        for i, (name, low, high) in enumerate(visible_regions):
            row, col = divmod(i, ncols)
            subgs = gs[row, col].subgridspec(
                2, 1, height_ratios=[2.7, 1], hspace=0.06
            )
            ax_flux = fig.add_subplot(subgs[0, 0])
            ax_residual = fig.add_subplot(subgs[1, 0], sharex=ax_flux)
            axes_by_region[name] = (ax_flux, ax_residual)

            select = np.isfinite(wave) & (wave >= low) & (wave <= high)
            xx, yy, ee, mm = wave[select], flux[select], sigma[select], fit_mask[select]
            good_data = np.isfinite(yy) & np.isfinite(ee) & (ee > 0)
            if show_errors and np.any(good_data):
                ax_flux.errorbar(
                    xx[good_data], yy[good_data], yerr=ee[good_data],
                    color=colors_by_region["data"], ecolor=(0.3, 0.3, 0.3, 0.26),
                    fmt="-", lw=0.75, elinewidth=0.6, capsize=0,
                    label="Obs.", zorder=2,
                )
            else:
                ax_flux.plot(xx, yy, color=colors_by_region["data"],
                             lw=0.85, label="Obs.", zorder=2)

            if show_components:
                for values, label, color, linestyle, linewidth in component_curves:
                    component_local = values[select]
                    if not np.any(np.isfinite(component_local)):
                        continue
                    # Do not clutter a region with components that are identically zero.
                    if not np.any(np.abs(np.nan_to_num(component_local)) > 0):
                        continue
                    handle, = ax_flux.plot(
                        xx, component_local, ls=linestyle, color=color,
                        lw=linewidth, label=label, zorder=3,
                    )
                    legend_handles.setdefault(label, handle)

            model_line, = ax_flux.plot(
                xx, fit[select], color=colors_by_region["model"],
                lw=1.9, label="Model", zorder=4,
            )
            masked_shading(ax_flux, select)
            lim = local_flux_limits(select)
            if lim is not None:
                ax_flux.set_ylim(lim)
            ax_flux.set_xlim((low, high))
            ax_flux.set_title(name, fontsize=12)
            ax_flux.tick_params(labelbottom=False, labelsize=9)
            ax_flux.grid(alpha=0.10)

            if show_lines:
                for j, (line_name, center) in enumerate(_sheap_qso_lines(line_frame)):
                    if low <= center <= high:
                        ax_flux.axvline(center, color="0.45", ls="--",
                                        alpha=0.35, lw=0.8, zorder=0)
                        ax_flux.text(
                            center, (0.97, 0.82, 0.67)[j % 3], line_name,
                            rotation=90, transform=ax_flux.get_xaxis_transform(),
                            ha="right", va="top", fontsize=8, color="0.35",
                        )

            rr = residuals[select]
            good_resid = np.isfinite(rr)
            ax_residual.axhline(0, color="black", ls="--", lw=1.0)
            for level in (1, 2, 3):
                ax_residual.axhline(level, color="0.6", ls=":", lw=0.6)
                ax_residual.axhline(-level, color="0.6", ls=":", lw=0.6)
            ax_residual.scatter(
                xx[good_resid], rr[good_resid], s=8,
                color="#4C72B0", alpha=0.85, rasterized=True,
            )
            masked_shading(ax_residual, select)
            if residual_ylim is None:
                bound = (
                    max(3.0, float(np.nanpercentile(np.abs(rr[good_resid]), 99) * 1.1))
                    if np.any(good_resid) else 5.0
                )
                ax_residual.set_ylim(-bound, bound)
            else:
                ax_residual.set_ylim(residual_ylim)

            rms = float(np.sqrt(np.mean(rr[good_resid] ** 2))) if np.any(good_resid) else np.nan
            ax_residual.text(
                0.98, 0.92, f"RMS = {rms:.2f}σ  (N={good_resid.sum()})",
                transform=ax_residual.transAxes, ha="right", va="top", fontsize=8,
            )
            ax_residual.set_ylabel(r"Res. [$\sigma$]", fontsize=10)
            ax_residual.set_xlabel("Rest wavelength [Å]", fontsize=10)
            ax_residual.tick_params(labelsize=9)
            ax_residual.grid(alpha=0.10)

        if add_legend:
            # Include components even though they live in the zoom axes.
            h, l = overview.get_legend_handles_labels()
            unique = dict(zip(l, h))
            unique.update(legend_handles)
            overview.legend(unique.values(), unique.keys(), loc="upper right",
                            frameon=False, fontsize=9, ncol=min(4, len(unique)))

        if save is not None:
            fig.savefig(save, dpi=dpi, bbox_inches="tight")
        if show:
            plt.show()
        return fig, {"overview": overview, "regions": axes_by_region,"visible_regions":visible_regions}
