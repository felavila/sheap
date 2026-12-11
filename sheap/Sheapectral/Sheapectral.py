"""
Main sheap Interface
====================

Provides the `Sheapectral` class, the high-level entry point for
loading, correcting, fitting, and analyzing AGN spectra with *sheap*.

Contents
--------
- **Spectral I/O**: load spectra from arrays or files.
- **Corrections**: apply Galactic extinction and redshift corrections.
- **Modeling**: build complex spectral regions via `SheapModelBuilder`.
- **Fitting**: run JAX-based optimization with `SheapModelFitting`.
- **Posterior Sampling**: estimate parameters using single, pseudo-MC, MC, or MCMC.
- **Persistence**: save/load full state with pickle.
- **Visualization**: quicklook plotting and model visualization with `SheapPlot`.

Notes
-----
- Input spectra are expected in shape `(n_objects, 3[,4], n_pixels)`,
  with channels = (wavelength, flux, error[, wdisp]).
- Velocity resolution (FWHM) is computed from dispersion when available.
- Main workflow:

  .. code-block:: python

	 sheap = Sheapectral("spectrum.fits", z=0.5, coords=(l, b))
	 sheap.makemodel(6500, 6600, n_narrow=1, n_broad=2)
	 sheap.fitmodel()
	 sheap.posteriors(sampling_method="montecarlo")

- Results are stored in `self.result` (`SheapResult`).
"""

from __future__ import annotations

__author__ = 'felavila'


__all__ = ["Sheapectral","logger",]

import logging
import pickle
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import jax.numpy as jnp
import numpy as np

from sheap.Core import SpectralLine,SheapResult,ArrayLike

from sheap.Sheapectral.Utils.SpectralSetup import pad_error_channel,ensure_sfd_data,profile_functions_from_region_list,paramclass2list,list2paramclass
from sheap.Sheapectral.Utils.Tools import _result_panda,_quicklook,_plot_redshift_signal2noise_distribution,_plot_chi2,_plot_param_distribution
from sheap.SheapModelFitting.SheapModelFitting import SheapModelFitting
from sheap.SheapModelBuilder.SheapModelBuilder import SheapModelBuilder
from sheap.SheaProducts.SheaProducts import SheaProducts
from sheap.Plotting.SheapPlot import SheapPlot
from sheap.Utils.Constants  import DEFAULT_C_KMS
from sheap.Utils.BasicFunctions import vac_to_air


logger = logging.getLogger(__name__)

#WE CAN mode fast, we will stay in this 32 to go faster. 
#TODO -> helper to given "samples_phys" params can calculate again the SheaProducts
#TODO -> update this part to be able to show the actual name of the parameter lets say line with 0,1,2,3,4 is easier for code reason but for visualitation could be messy 
#TODO -> check the buge associated to have nan in the flux chanel is best change for 0 and just bust the error
class Sheapectral:
	"""
	Main interface class for loading, correcting, fitting, and analyzing AGN spectra.

	This class handles:
	- Spectral I/O and validation
	- Extinction and redshift correction
	- Spectral region definition and model building
	- JAX-based optimization and uncertainty estimation
	- Posterior sampling using Monte Carlo or MCMC
	- Saving/loading results from pickle
	- Quick visualization and result summaries

	Parameters
	----------
	spectra : str or jnp.ndarray
		Input spectra. If a string, it should be a path to a file readable by `np.loadtxt`.
		Expected shape after parsing: (n_objects, 3[, or 4], n_pixels).
	z : float or jnp.ndarray, optional
		Redshift(s) for each spectrum. Scalar or 1D array of shape (n_objects,).
	coords : jnp.ndarray, optional
		Galactic coordinates (l, b) for extinction correction, shape (n_objects, 2).
	ebv : jnp.ndarray, optional
		E(B-V) values. If not provided, estimated from `coords` using the SFD map.
	names : list of str, optional
		Object names. Defaults to stringified index if not given.
	extinction_correction : {'pending', 'done'}, optional
		Whether to apply extinction correction during initialization.
	redshift_correction : {'pending', 'done'}, optional
		Whether to apply redshift correction during initialization.
	**kwargs
		Additional arguments passed to underlying utilities.

	Attributes
	----------
	spectra : jnp.ndarray
		3D array with shape (n_objects, 3, n_pixels) [wavelength, flux, error].
	wdisp : jnp.ndarray or None
		Wavelength dispersion (if available) per pixel.
	fwhm_lambda : jnp.ndarray
		Instrumental resolution in Angstroms, if `wdisp` provided.
	fwhm_kms : jnp.ndarray
		Instrumental resolution in km/s.
	result : SheapResult
		#TODO maybe change this name
		Output of the fitting routine, including parameters and metadata.
	modelbuild : SheapModelBuilder
		Configuration used to build the model region.
	plotter : SheapPlot
		Plotting backend object.

	Methods
	-------
	makemodel(xmin, xmax, n_narrow=1, n_broad=1, **kwargs)
		Create a model from line and continuum definitions.
	
	fitmodel(...)
		Perform spectral model fitting using the configured model.
	
	estimate_posteriors(...)
		Estimate posterior distributions using MC or MCMC or just give and estimation of the params.

	save_to_pickle(filepath)
		Save object state to a pickle file.

	from_pickle(filepath)
		Load a `Sheapectral` instance from a saved pickle.

	result_panda(n)
		Return a Pandas DataFrame of the fit parameters for object `n`.

	quicklook(idx, ax=None, xlim=None, ylim=None)
		Plot flux + error for spectrum `idx`.

	modelplot
		Return or initialize plotting interface (SheapPlot).
	"""
	avalaible_instruments = ["desi","4most","sdss"]
	def __init__(
		self,
		spectra: Union[str, jnp.ndarray] = None,
		z: Optional[Union[float, jnp.ndarray]] = None,
		coords: Optional[jnp.ndarray] = None,
		ebv: Optional[jnp.ndarray] = None,
		names: Optional[list[str]] = None,
		extinction_correction: str = "pending",  # this only can be pending or done
		redshift_correction: str = "pending",  # this only can be pending or done
		wavelength_correction: str ="done", #the code assumes that the wavelenght is already in air
		verbose=True,
		spectral_path = None,
		instrument = "None",
		**kwargs,):
		
		"""
		Initialize Sheapectral object, load and optionally correct spectra.

		Parameters
		----------
		spectra : str or jnp.ndarray
			Path to data file or array of raw spectra.
		z : float or jnp.ndarray (N,) shape,optional
			Redshift(s) to apply; repeated if scalar.
		coords : ?
			Coordinates for extinction map lookup.
		ebv : ?
			E(B-V) values, overrides coords-based estimation.
		names : list of str, optional
			Names for each spectrum.
		extinction_correction : {'pending', 'done'}, optional
			Control flag for extinction step.
		redshift_correction : {'pending', 'done'}, optional
			Control flag for redshift step.
		**kwargs : ?
			Additional parameters passed internally.
		"""
		
		self.log = logging.getLogger(self.__class__.__name__)
		self.extinction_correction = extinction_correction
		self.redshift_correction = redshift_correction
		self.wavelength_correction = wavelength_correction
		self.coords = coords  # may be None – handle carefully downstream
		if spectra is None and spectral_path is not None and instrument.lower() in self.avalaible_instruments:
			spectra,coords = self._read_spectra(spectral_path,instrument)
			if self.coords is None:
				self.coords = coords
		
		spec_arr = self._load_spectra(spectra)
		if spec_arr.shape[1] == 4:
			self.wdisp = spec_arr[:,3,:]
			spec_arr = spec_arr[:,[0,1,2],:]
		self.spectra = pad_error_channel(spec_arr)
	
		self.wdisp = None
		if self.wdisp is not None:
			#Velocity scale in km/s per pixel (eq.8 of Cappellari 2017)
			#This aprouch only is usseful for log sample spectra
			# Resolution fwhm_lambda of every pixel, in Angstroms
			self.velscale = np.log(np.atleast_2d(self.spectra[:,0,-1]/self.spectra[:,0,0]).T)/(self.spectra.shape[2]- 1 ) * DEFAULT_C_KMS
			self.dlam = np.gradient(self.spectra[:,0,:],axis=1)   
			self.fwhm_lambda = 2.355 * self.wdisp * self.dlam #A
			self.fwhm_kms = self.fwhm_lambda / self.spectra[:,0,:] * DEFAULT_C_KMS
			# in cases without wdisp 
			#     
		
		if self.coords is None:
			if verbose:
				print("Coords not informed the code will assume extinction_correction = done")
			self.extinction_correction = "done"#<
		self.ebv = ebv
		self.z = self._prepare_z(z, self.spectra.shape[0])
		self.names = (np.atleast_1d(names) if names is not None else np.arange(self.spectra.shape[0]).astype(str))
		assert len(self.z) == self.spectra.shape[0], ("The number of redshifts and spectra must be the same. " f"Got {len(self.z)} redshifts and {self.spectra.shape[0]} spectra.")
		self.was_perform_the_correction = False
		if wavelength_correction == "pending":
			# this should be add to the save part and when is light save it should be put as True but when is full it should be puth as False is the only way
			if verbose:
				print("wavelength correction will be do it, change 'wavelength_correction' to done if you want to avoid this step")
			self.wavelength_correction = "done"
			self.was_perform_the_correction = True  
			self.spectra = self.spectra.at[:, 0, :].set(vac_to_air(self.spectra[:, 0, :]))
		
		if self.names.shape[0] !=self.spectra.shape[0]:
			if verbose:
				print(f"The number of names ({len(self.names.shape[0])}) is different from the number of spectra ({self.spectra.shape[0]}) the code will use the inner names")
			self.names = np.arange(self.spectra.shape[0]).astype(str)
		
		if self.extinction_correction == "pending" and (self.coords is not None or self.ebv is not None):
			if verbose:
				print("extinction correction will be do it, change 'extinction_correction' to done if you want to avoid this step")
			self._apply_extinction()
			self.extinction_correction = "done"
		
		if self.redshift_correction == "pending" and self.z is not None:
			if verbose:
				print("redshift correction will be do it, change 'redshift_correction' to done if you want to avoid this step")
			self._apply_redshift()
			self.redshift_correction = "done"

		self._sheap_set_up()
		self.default_limits = (float(np.min(self.spectra[:,0,:])),float(np.max(self.spectra[:,0,:])))
		self.snr = np.nanmean(self.spectra[:, 1, :] / self.spectra[:, 2, :], axis=1) #signal to noise
		
	def _read_spectra(self,spectral_path,instrument):
		from sheap.Utils.SpectralReaders import (parallel_reader,rebin_spectra_list,)
		print(f"Reading {len(spectral_path)} spectra")
		reader_function = f"fits_reader_{instrument.lower()}"
		coords_reader, _, spectra_list = parallel_reader(spectral_path, function=reader_function,)
		self.instrument= instrument.lower()
		self.spectral_path = spectral_path

		return spectra_list,coords_reader

	def _load_spectra(self, spectra: Union[str, ArrayLike]) -> jnp.ndarray:
		"""
		Load spectra from file or array.

		Parameters
		----------
		spectra : str, Path, np.ndarray, list, or jnp.ndarray
			Input data source.

		Returns
		-------
		jnp.ndarray
			Array of shape (n_objects, channels, n_pixels).

		Raises
		------
		TypeError
			If input type is unsupported.
		"""        
		if isinstance(spectra, (str, Path)):
			arr = np.loadtxt(spectra)
			return jnp.array(arr).T  # ensure (c, λ) then transpose later
		elif isinstance(spectra, np.ndarray):
			if len(spectra.shape)==2 and spectra.shape[0]>2:
				spectra = spectra[None,:]
			return jnp.array(spectra)
		elif isinstance(spectra,list):
			return jnp.array(spectra)
		elif isinstance(spectra, jnp.ndarray):
			if len(spectra.shape)==2 and spectra.shape[0]>2:
				spectra = spectra[None,:]
			return spectra
		raise TypeError("spectra must be a path or ndarray")

	def _prepare_z(self, z: Optional[Union[float, ArrayLike]], nobj: int) -> Optional[jnp.ndarray]:
		"""
		Normalize redshift input to array form.

		Parameters
		----------
		z : float, array-like, or None
			Input redshift(s).
		nobj : int
			Number of spectra objects.

		Returns
		-------
		jnp.ndarray or None
			Array of length nobj or None if z was None.
		"""
		if z is None:
			print("Redshift not informed the code will use z=0 and redshift_correction = done")
			self.redshift_correction = "done"
			return jnp.repeat(0, nobj)
		if isinstance(z, (int, float)):
			return jnp.repeat(z, nobj)
		return jnp.array(z)

	def _apply_extinction(self) -> None:
		"""
		Apply Galactic extinction correction to the flux and error channels.

		Uses Cardelli et al. (1989) law; if coords provided, uses SFD map.

		Parameters
		----------
		None

		Returns
		-------
		None
		"""
		from sfdmap2 import sfdmap
		from sheap.Sheapectral.Utils.BasicCorrections import unred
		ebv = self.ebv
		if self.coords is not None:
			self.coords = jnp.array(self.coords)
			l, b = self.coords.T  # type: ignore[union-attr]
			sfd_path = Path(__file__).resolve().parent.parent / "SuportData" / "sfddata/"
			ensure_sfd_data(sfd_path)
			ebv_func = sfdmap.SFDMap(sfd_path).ebv
			ebv = ebv_func(l, b)
		corrected = unred(*np.swapaxes(self.spectra[:, [0, 1], :], 0, 1), ebv)
		# propagate to error channel proportionally as pyqso
		ratio = corrected / self.spectra[:, 1, :]
		self.spectra = self.spectra.at[:, 1, :].set(corrected)
		self.spectra = self.spectra.at[:, 2, :].multiply(ratio)

	def _apply_redshift(self) -> None:
		"""
		Apply redshift correction (deredshift) to wavelength axis.

		Parameters
		----------
		None

		Returns
		-------
		None
		"""
		from sheap.Sheapectral.Utils.BasicCorrections import deredshift
		self.spectra = deredshift(self.spectra, self.z)
	

	def _sheap_set_up(self):
		"""
		Ensure spectra have leading object axis, record shape and NaN mask.

		Parameters
		----------
		None

		Returns
		-------
		None
		"""
		
		if len(self.spectra.shape) <= 2:
			self.spectra = self.spectra[jnp.newaxis, :]
		self.spectra_shape = self.spectra.shape  # ?
		self.spectra_nans = jnp.isnan(self.spectra)
		c1 = self.spectra[:, 1, :]
		c1 = jnp.where(jnp.isnan(c1), 0.0, c1)
		c2 = self.spectra[:, 2, :]
		invalid_flux = ~jnp.isfinite(c1)
		invalid_error = ~jnp.isfinite(c2) | (c2 <= 0.0)
		invalid_pixel = invalid_flux | invalid_error
		c2 = jnp.where(invalid_pixel, 3.4028235e+38, c2)#max float32
		# write back functionally
		self.spectra = self.spectra.at[:, 1, :].set(c1)
		self.spectra = self.spectra.at[:, 2, :].set(c2)

	def quicklook(self, idx: list, ax=None, xlim=None, ylim=None,add_text=True,figsize= (15, 5)):
		kwargs = locals().copy()
		kwargs.pop("self")
		spectra,names,z = self.spectra,self.names,self.z
		return _quicklook(spectra,names,z,**kwargs)


  
	def makemodel(self,limits: tuple = None ,n_narrow: int = 1,n_broad: int = 1,group_method=True,
					add_balmer_continuum = True ,add_balmerhighorder_continuum = True,narrow_mode = "region", broad_mode = "region",**kwargs):
		"""
		Initialize a SheapModelBuilder for later fitting.

		Parameters
		----------
		limits : tuple  xmin,xmax
		
		n_narrow : int, optional
			Number of narrow components per line.
		n_broad : int, optional
			Number of broad components per line.
		**kwargs : ?
			Additional SheapModelBuilder options.

		Returns
		-------
		None
		"""
		if "xmax" not in kwargs.keys() and "xmin" not in  kwargs.keys():
			if not limits: 
				kwargs["xmin"],kwargs["xmax"] = self.default_limits
			else:
				kwargs["xmin"],kwargs["xmax"] = min(limits),max(limits)
		if kwargs.get("verbose",True):
			print(f"The restframe wavelength limites are {kwargs["xmin"]}-{kwargs["xmax"]}")
		if kwargs["xmin"] < 3600 and add_balmer_continuum:
			#3000–3646
			add_balmer_continuum = add_balmer_continuum
		if (3700 > kwargs["xmin"] and 3910 < kwargs["xmax"]) and add_balmerhighorder_continuum:
			#3646-3910
			add_balmerhighorder_continuum = add_balmerhighorder_continuum
		
		self.modelbuild = SheapModelBuilder(n_narrow=n_narrow,n_broad=n_broad,group_method=group_method,
										add_balmerhighorder_continuum=add_balmerhighorder_continuum, add_balmer_continuum= add_balmer_continuum,
										narrow_mode = narrow_mode,broad_mode =broad_mode,  **kwargs)
	

	def fitmodel(self,run_fit=True, list_num_steps=[1_000],list_learning_rate = [1e-2],profile: str ='gaussian'
				,add_penalty_function=False,method="adam",limits_overrides={},mask_list=[],shared_params = [],
				penalty_weight: float = 0.00 ,curvature_weight: float = 0.0,smoothness_weight: float = 0.0,max_weight: float = 0.0, 
				batch_mode: str = "independent",
				convergence_options: Optional[Dict] = None,
				global_reduction: str = "sum" ,covariance_error = False):
		"""
		Execute fitting of the prepared region on the spectra.

		Parameters
		----------
		list_num_steps : list of int, optional
			Maximum optimization steps per routine stage.
		run_uncertainty_params : bool, optional
			Whether to compute parameter uncertainties.
		profile : str, optional
			Line profile type for fitting.
		list_learning_rate : list of float, optional
			Learning rates for each stage.
		run_fit : bool, optional
			If False, construct the SheapModelFitting object without fitting.
		add_penalty_function : bool, optional
			If True, include host-model penalty.
			
		Raises
		------
		RuntimeError
			If makemodel() was not called first.

		Returns
		-------
		None
		"""
		if not hasattr(self, "modelbuild"):
			#raise RuntimeError("makemodel() must be called before fitmodel()")
			print("The model will be the default if you preffer other model run first makemodel()")
			self.makemodel()
		self.fitting_class = SheapModelFitting.from_builder(self.modelbuild,limits_overrides=limits_overrides,profile=profile) #until here only uses the things that it knows from modelbuild

		spectra = self.spectra.astype(jnp.float32)
		
		if run_fit:
			Warning(f"You selected run_fit = {run_fit}, if you want run the fit change to True")
			self.fitting_class(spectra,list_num_steps = list_num_steps,list_learning_rate =list_learning_rate,
								covariance_error= covariance_error,add_penalty_function=add_penalty_function,method=method,
								penalty_weight= penalty_weight, curvature_weight= curvature_weight,
								smoothness_weight= smoothness_weight,max_weight= max_weight,mask_list=mask_list,shared_params=shared_params,
								batch_mode = batch_mode,convergence_options=convergence_options,global_reduction=global_reduction)

			self.spectral_model = self.fitting_class.model #the actual model is
			self.params_class = self.fitting_class.params_class
			

			
			fit_output = self.fitting_class.sheapresult
			fit_output.source = "computed"
			self.result = SheapResult(
				params=fit_output.params,
				uncertainty_params=fit_output.uncertainty_params,
				mask=fit_output.mask,
				profile_functions=fit_output.profile_functions,
				profile_names=fit_output.profile_names,
				loss=fit_output.loss,
				profile_params_index_list=fit_output.profile_params_index_list,
				initial_params=fit_output.initial_params.astype(jnp.float32),
				scale=fit_output.scale,
				params_dict=fit_output.params_dict,
				region_list=fit_output.region_list,
				model_keywords= fit_output.model_keywords,
				fitting_routine = fit_output.fitting_routine,
				constraints = fit_output.constraints.astype(jnp.float32),
				source=fit_output.source,
				dependencies=fit_output.dependencies,
				residuals = fit_output.residuals,
				free_params = fit_output.free_params,
				chi2_red = fit_output.chi2_red,
				fitkwargs = fit_output.fitkwargs,
    			elapsed_time= fit_output.elapsed_time)
			#del self.fitting_class #free memory
			self.plotter = SheapPlot(sheap=self)
	
	def estimate_posteriors(self,sampling_method="single", num_samples: int = 50, key_seed: int = 0,summarize=False
                         ,overwrite=False, num_warmup=500,n_random=1_000,frac_box_sigma=0.02,k_sigma=0.3
                         ,only_sheaproducts=False,**kwargs):
		"""
		Estimate or sample posterior distributions of fit parameters.

		Parameters
		----------
		sampling_method : {'single', 'pseudomontecarlo', 'mcmc',"montecarlo"}
			Sampling algorithm to use.
		num_samples : int, optional
			Number of samples to draw.
		key_seed : int, optional
			Random seed for reproducibility.
		summarize : bool, optional
			If True, compute summary statistics.
		overwrite : bool, optional
			If True, rerun even if posterior exists.
		num_warmup : int, optional
			Warm-up steps for MCMC.
		n_random : int, optional
			Number of initial random positions for MCMC.
		extra_products : bool, optional
			Return additional diagnostics.

		Returns
		-------
		ParameterEstimation or dict
			Posterior object or results dictionary.

		Raises
		------
		RuntimeError
			If fit has not been run (`self.result` missing).
		"""
		avalaible_methods = ["single","none","montecarlo"]
		#TODO implement the other methods.
		from sheap.MasterSampler.MasterSampler import MasterSampler
		import time
  
		if not hasattr(self, "result"):
			raise RuntimeError("self.result should exist to run this.")

		if sampling_method not in avalaible_methods:
			raise ValueError(
 					f"Unknown sampling method '{sampling_method}'. "
 					f"Available methods: single, {avalaible_methods}")

		if self.result.posterior is None:
			self.result.posterior = {}
		if sampling_method in self.result.posterior and not overwrite:
			raise RuntimeError(f"Posterior for method '{sampling_method}' already exists. " "Use overwrite=True to recompute it.")

		PM = MasterSampler(sheap = self)
		if sampling_method == "none":
			print("Nothing will run if you dont choose between sampling_method [single, pseudomontecarlo, montecarlo, mcmc")
			return PM 
		
		if sampling_method == "single":
			time_init = time.time()
			dic_posterior_params = PM.montecarlosampler(num_samples=1,key_seed=key_seed,summarize=summarize,frac_box_sigma=frac_box_sigma,k_sigma=k_sigma)
			self.result.posterior[sampling_method] = {"posterior_result": dic_posterior_params,"num_samples": num_samples,"key_seed": key_seed,"summarize": summarize,"time_elapsed": time.time() - time_init}
			
		elif sampling_method == "montecarlo":
			time_init = time.time()
			dic_posterior_params = PM.montecarlosampler(num_samples=num_samples,key_seed=key_seed,summarize=summarize,frac_box_sigma=frac_box_sigma,k_sigma=k_sigma)
			self.result.posterior[sampling_method] = {"posterior_result": dic_posterior_params,"num_samples": num_samples,"key_seed": key_seed,"summarize": summarize,"time_elapsed": time.time() - time_init}
	
		else:
			raise ValueError(
				f"Unknown sampling method '{sampling_method}'. "
					"Available methods: single, pseudomontecarlo, montecarlo, mcmc.")
	
	
	@classmethod
	def from_pickle(cls, filepath: Union[str, Path],verbose=True) -> Sheapectral:
		"""
		Load a saved Sheapectral instance from a pickle file.

		Parameters
		----------
		filepath : str or Path
			Path to the pickle file created by save_to_pickle().

		Returns
		-------
		Sheapectral
			Restored object with loaded spectra and results.
		"""
		from sheap.Profiles.Utils import make_fused_profiles
		#print(filepath)
		filepath = Path(filepath)
		with open(filepath, "rb") as f:
			data = pickle.load(f)
		#This assumes that the wavelength is in air
		if "spectra" in data.keys():
			obj = cls(
				spectra=data["spectra"],
				z=data["z"],
				names=data["names"],
				coords=data["coords"],
				extinction_correction=data["extinction_correction"],
				redshift_correction=data["redshift_correction"],
				wavelength_correction = data.get("wavelength_correction","done")
			)
		else:
			print("Light reading mode")
			obj = cls(z=data["z"],
					names=data["names"],
					extinction_correction=data["extinction_correction"],
					redshift_correction=data["redshift_correction"],
					wavelength_correction = data.get("wavelength_correction","done"),
					spectral_path = data["spectral_path"],
					instrument = data["instrument"]
				)

		
		# small helper to read older versions -> removing it soon
		region_list = data.get("region_list", [])
		if "complex_region" in data.keys():
			region_list = data.get("complex_region", [])
		obj.region_list = [SpectralLine(**i) for i in region_list]
		if "SheapModelBuilder_kwargs" in data.keys():
			if verbose:
				print("Model loaded as modelbuild")
			data.get("SheapModelBuilder_kwargs")["verbose"] = verbose
			obj.makemodel(**data.get("SheapModelBuilder_kwargs"))
		if "paramclass_list" in data.keys():
			if verbose:
				print("params_class loaded")
			obj.params_class = list2paramclass(data.get("paramclass_list"))
		profile_names = data.get("profile_names", [])
		obj.result = SheapResult(
			params=jnp.array(data.get("params")),
			uncertainty_params=jnp.array(data.get("uncertainty_params", jnp.zeros_like(data.get("params")))),  #this could be removed?
			initial_params=jnp.array(data.get("initial_params")),
			constraints = data.get('constraints'),
			mask=jnp.array(data.get("mask")),
			profile_functions= profile_functions_from_region_list(obj.region_list) ,
			profile_names=profile_names,
			profile_params_index_list=data.get("profile_params_index_list"),
			params_dict=data.get("params_dict"),
			loss=None,  # Not saved currently, could be added if needed
			scale=data.get("scale"),  # Not saved currently, could be added if needed
			region_list=obj.region_list,
			model_keywords=data.get("model_keywords"),
			dependencies = data.get("dependencies"),
			source=data.get("source", "pickle"),
			fitting_routine = data.get("fitting_routine"),
			free_params= data.get("free_params"),
			residuals= data.get("residuals"),
			posterior = data.get("posterior"),
			chi2_red = data.get("chi2_red"),
			fitkwargs = data.get("fitkwargs"),
			elapsed_time= data.get("elapsed_time"),
			params_class = obj.params_class)
		#also is inside the sheapmodel inside sheapresult
		obj.spectral_model = make_fused_profiles(obj.result.profile_functions)
		obj.plotter = SheapPlot(sheap=obj)
		return obj
	
	def _save(self,save_mode):
		"""
		Internal: assemble a dict of object state for pickling.

		Returns
		-------
		dict
			Keys/values for spectra, results, and metadata.
		"""
		_region_list = [i.to_dict() for i in self.result.region_list]
		wavelength_correction = self.wavelength_correction
		if save_mode=="classical":
			dic_ = {
				"spectra": np.array(self.spectra),
				"coords": np.array(self.coords),#mmmm
				}
		elif save_mode=="light":
			if self.was_perform_the_correction:
				wavelength_correction = "pending"
			dic_ = {"spectral_path": self.spectral_path,
					"instrument":self.instrument,}

			print("WORK IN PROGRESS")
			#light save sheap should save only the paths of the files, then if the key "paths" is in the pickle run the read directly from the class 
			#the relevant paths should be shape
		#yesoryestbs
		dic_.update({"extinction_correction":"pending",
					 "redshift_correction": "pending",
					"wavelength_correction":wavelength_correction,
					"names": self.names,					
					"z": np.array(self.z),
					"params": np.array(self.result.params),
					"uncertainty_params": np.array(self.result.uncertainty_params),#tbremove
					"initial_params": np.array(self.result.initial_params),  # explicitly saved
					"params_dict": self.result.params_dict,
					"mask": np.array(self.result.mask),
					"region_list": _region_list,
					"profile_params_index_list": self.result.profile_params_index_list,
					"profile_names": self.result.profile_names,
					"fitting_routine": self.result.fitting_routine,
					"model_keywords": self.result.model_keywords,
					"source": self.result.source,
					"scale":np.array(self.result.scale),
					'constraints':np.array(self.result.constraints),
					'dependencies': self.result.dependencies,
					'residuals' : np.array(self.result.residuals),#residuals should be calculated in the results
					'free_params' : self.result.free_params,
					'chi2_red' : np.array(self.result.chi2_red),
					"posterior" : self.result.posterior,
					"fitkwargs":self.result.fitkwargs,
					"elapsed_time":self.result.elapsed_time,
					"SheapModelBuilder_kwargs":self.modelbuild.kwargs,
					"paramclass_list": paramclass2list(self.params_class),
					#"save_mode":save_mode #
				})
		#print(dic_.keys())
		estimated_size = sys.getsizeof(pickle.dumps(dic_))
		print(f"Estimated pickle size: {estimated_size / 1024:.2f} KB")

		return dic_

	def save_to_pickle(self, filepath: Union[str, Path],save_mode="classical"):
		"""
		Save the current object state to a pickle file (.pkl).

		Parameters
		----------
		filepath : str or Path
			Destination path for the pickle.
		save_mode: str
			can be classical or light

		Returns
		-------
		None
		"""
		filepath = Path(filepath)
		with open(filepath, "wb") as f:
			pickle.dump(self._save(save_mode), f)
	

	def result_panda(self, n: int, param_filter: str | None = None, regex: bool = False, case: bool = True):
		if not hasattr(self, "result"):
			raise RuntimeError("self.result should exist to run this.")
		kwargs = locals().copy()
		kwargs.pop("self")
		return _result_panda(self.result, **kwargs)

	#Plots
	@property
	def plot_redshift_signal2noise_distribution(self):
		z,spectra = self.z,self.spectra
		return _plot_redshift_signal2noise_distribution(z,spectra)
	
	@property
	def plot_chi2(self):
		if not hasattr(self, "result"):
			raise RuntimeError("self.result should exist to run this.")
		return _plot_chi2(self.result)
		

	def plot_param_distribution(self,param_name,no_log=False):
		if not hasattr(self, "result"):
			raise RuntimeError("self.result should exist to run this.")
		kwargs = locals().copy()
		kwargs.pop("self")
		_plot_param_distribution(self.result,**kwargs)
	
	@property
	def modelplot(self):
		"""
		Get or initialize the SheapPlot plotting interface.
		TODO modelplot or plotter?

		Returns
		-------
		SheapPlot
			Plotting backend for spectra and fit results.

		Raises
		------
		RuntimeError
			If no fit result exists.
		"""
		if not hasattr(self, "plotter"):
			if hasattr(self, "result"):
				self.plotter = SheapPlot(sheap=self)
			else:
				raise RuntimeError("No fit result found. Run `fitmodel()` first.")
		return self.plotter


	def _calcualte_d(self,cosmo=None,H0=70,Om0=0.3):
		from astropy.cosmology import FlatLambdaCDM
		from sheap.Utils.Constants import cm_per_mpc
		
		if cosmo is None:
			self.cosmo = FlatLambdaCDM(H0=H0, Om0=Om0)
		else:
			self.cosmo = cosmo

		d = self.cosmo.luminosity_distance(self.z).value * cm_per_mpc
		return d
	
	def _recalculate_products(self,sampling_method=None,extra_products=False):
		from sheap.MasterSampler.MasterSampler import MasterSampler
		import time
		from tqdm import tqdm
		if hasattr(self.result, "posterior"):
			keys = list(self.result.posterior.keys())
			if len(keys)==1:
				print(keys[0], "will be recalculated")
				sampling_method = keys[0]
			elif len(keys) >= 2:
				self.result.posterior[sampling_method]
			PM = MasterSampler(sheap = self)
			PM.method = sampling_method
			if sampling_method == "single":
				SP = SheaProducts(samplerclass=PM,method="direct")
				dic_posterior_params = SP.calculate_sheap_products(summarize=False,extra_products=extra_products)
				self.result.posterior[sampling_method] = {"posterior_result": dic_posterior_params}
			SP = SheaProducts(samplerclass=PM,method="sampled")
			previous_producs = self.result.posterior[sampling_method]["posterior_result"]
			names = list(previous_producs.keys())
			iterator = tqdm(names, total=len(names), desc="Re-Getting posterior-params")
			
			for n, name_i in enumerate(iterator):#SP.calculate_sheap_products_sampled(n,samples,extra_products=True)
				t0 = time.perf_counter()
				self.result.posterior["montecarlo"]["posterior_result"][name_i].update(SP.calculate_sheap_products_sampled(n,previous_producs[name_i]["samples_phys"],extra_products=extra_products))	
				t1 = time.perf_counter()
				iterator.set_postfix({"it_s": f"{(t1 - t0):.4f}"})

#  def _build_params_class(self,initial_params,shared_params=[]):
# 		tied_map = {T[1]: T[2:] for  T in self.dependencies}
# 		self.tied_map  = flatten_tied_map(tied_map)
# 		return build_Parameters(tied_map,self.params_dict,initial_params,self.constraints,shared_params=shared_params)