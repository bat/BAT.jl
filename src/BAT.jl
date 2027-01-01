# This file is a part of BAT.jl, licensed under the MIT License (MIT).

module BAT

using Base.Threads

# import Base.Math.JuliaLibm

using Dates
using Distributed
using LinearAlgebra
using Markdown
using Printf
using Random
using Statistics

import Adapt
using Adapt: adapt

using AffineMaps
using ArgCheck
using ArraysOfArrays
using AutoDiffOperators
using ChangesOfVariables
using Clustering
using Colors
using Compat: @compat
using DensityInterface
using Distributions
using DocStringExtensions
using DoubleFloats
using ElasticArrays
using FFTW
using FillArrays
using FillArrays: AbstractFill, getindex_value
using FunctionChains
using IntervalSets
using InverseFunctions
using KernelDensity
using LaTeXStrings
using MacroTools
using MatrixShapedOperators: woodbury_operator, rowgram_factor
using ParallelProcessingTools
using Parameters
using PDMats
using PositiveFactorizations
using RecipesBase
using ScopedSettings: ScopedSettings, ScopedSetting, Unchanged, unchanged
using StaticArrays
using StatsBase
using StructArrays
using Tables
using ValueShapes

import ChainRulesCore
import EmpiricalDistributions
import HypothesisTests
import Measurements
import Sobol
import StableRNGs
import TypedTables
import ZygoteRules

using Accessors: @set, @reset
using OneTwoMany: getsecond

import HeterogeneousComputing
using HeterogeneousComputing: AbstractComputeUnit, ComputeUnitIndependent, CPUnit, is_host_unit
using HeterogeneousComputing: GenContext, get_rng, get_precision, get_compute_unit, get_gencontext, allocate_array
using HeterogeneousComputing: has_rng_streamkey, rng_streamkey, rootrng, subrng

import StaticThings
using StaticThings: IntegerLike, RealLike, asnonstatic

import MeasureBase
using MeasureBase: AbstractMeasure, DensityMeasure, Likelihood
using MeasureBase: basemeasure, getdof, likelihoodof, testvalue
using MeasureBase: pushfwd
using MeasureBase: transport_to, transports, transports_with_ladj, TransportFunction, transport_target
using MeasureBase: StdUniform, StdNormal, Half
using MeasureBase: asmeasure, AsMeasure, Dirac, mbind, mintegrate, mintegrate_exp
using MeasureBase: productmeasure, insupportof
using MeasureBase: logdensities
using MeasureBase: PowerMeasure, marginals
using MeasureBase: WeightedMeasure, weightedmeasure
using MeasureBase: massof

using MeasureBase: PushforwardMeasure, gettransform
using MeasureBase: TransformVolCorr as PushFwdStyle, NoVolCorr as ChangeRootMeasure, WithVolCorr as KeepRootMeasure

import MeasureBase.pwr_base as _pwr_base
import MeasureBase.pwr_axes as _pwr_axes
import MeasureBase.pwr_size as _pwr_size


using IntervalSets: Domain

import LazyReports
using LazyReports: LazyReport, lazyreport, lazyreport!, lazytable

using ChainRulesCore: AbstractTangent, Tangent, NoTangent, ZeroTangent, AbstractThunk, unthunk

using Functors: Functors, fmap

using LogarithmicNumbers: ULogarithmic

# For Dual specializations:
import ForwardDiff

using IrrationalConstants: log2π


include("utils/utils.jl")
include("rngs/rngs.jl")
include("distributions/distributions.jl")
include("variates/variates.jl")
include("transforms/transforms.jl")
include("densities/densities.jl")
include("measures/measures.jl")
include("algotypes/algotypes.jl")
include("initvals/initvals.jl")
include("statistics/statistics.jl")
include("optimization/optimization.jl")
include("samplers/samplers.jl")
include("integration/integration.jl")
include("algodefaults/algodefaults.jl")
include("plotting/plotting.jl")
include("extdefs/extdefs.jl")
include("deprecations.jl")

# Non-exported names that are part of the stable public API
# (see docs/src/stable_api.md):
@compat public AbstractMedianEstimator, AbstractModeEstimator, AbstractSamplingAlgorithm
@compat public ConvergenceTest, MGVISchedule

# Non-exported names that are part of the experimental API
# (see docs/src/experimental_api.md):
@compat public auto_renormalize, convert_for, evalmeasure_impl, validate_evalmeasure
@compat public enable_error_log, error_log, EvalException
@compat public ext_default, pkgext, PackageExtension
@compat public get_adselector, get_valid_adselector, set_rng
@compat public BinnedModeEstimator, PolarShellDistribution
@compat public MCMCChainStateInfo, MCMCProposal, MCMCProposalState
@compat public MCMCProposalTunerState, MCMCTransformTunerState
@compat public MeasureEvalInfo, SimpleMCMCProposalState

# include("precompile.jl")

end # module
