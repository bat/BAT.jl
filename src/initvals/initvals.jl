# This file is a part of BAT.jl, licensed under the MIT License (MIT).


# Variate types without a dedicated method (e.g. ShapedAsNT) pass through
# unchanged, like they did before the recursive-copy specializations:
_maycopy_val(x) = x
_maycopy_val(x::Number) = x
_maycopy_val(A::AbstractArray) = map(_maycopy_val, A)
_maycopy_val(tpl::Tuple) = map(_maycopy_val, tpl)
_maycopy_val(nt::NamedTuple) = map(_maycopy_val, nt)


# Initial values are drawn on the host, algorithms that run on other compute
# units move them there. The host RNG is seeded from the RNG of `context`:
function _host_context(context::BATContext)
    is_host_unit(get_compute_unit(context)) && return context
    cunit = CPUnit()
    return BATContext{get_precision(context)}(rootrng(cunit, get_rng(context)), cunit, get_adselector(context))
end


# Random variates from `src` with the variate shape of `target`, reshaped via
# the flat layout where the shapes differ:
function _rand_v_for_target(target::AbstractMeasure, src::AbstractMeasure, n::Integer, context::BATContext)
    xs = samplesof(evalmeasure(batmeasure(src), IIDSampling(nsamples = n), _host_context(context))).v
    _batch_with_shape(xs, varshape(batmeasure(target)))
end

function _rand_v_for_target(target::AbstractMeasure, src::DensitySampleMeasure, n::Integer, context::BATContext)
    idxs = _rand_subsample_idxs(get_gencontext(_host_context(context)), src, n)
    _batch_with_shape(samplesof(src).v[idxs], varshape(batmeasure(target)))
end

function _rand_v_for_target(target::AbstractMeasure, src::DensitySampleVector, n::Integer, context::BATContext)
    xs = samplesof(evalmeasure(src, RandResampling(nsamples = n), _host_context(context))).v
    _batch_with_shape(xs, varshape(batmeasure(target)))
end


"""
    struct InitFromTarget <: InitvalAlgorithm

Generates initial values for sampling, optimization, etc. by direct i.i.d.
sampling a suitable component of that target density (e.g. it's prior)
that supports it.

* If the target supports direct i.i.d. sampling, e.g. because it is a
  distribution, initial values are sampled directly from the target.

* If the target is a posterior density, initial values are sampled from the
  prior (or the prior's prior if the prior is a posterior itself, etc.).

* If the target is a sampled density, initial values are (re-)sampled from
  the available samples.

Constructors:

* ```$(FUNCTIONNAME)()```
"""
struct InitFromTarget <: InitvalAlgorithm end
export InitFromTarget


function get_initsrc_from_target end

get_initsrc_from_target(target::AbstractMeasure) = target
get_initsrc_from_target(target::WeightedMeasure) = get_initsrc_from_target(basemeasure(target))

get_initsrc_from_target(target::AbstractPosteriorMeasure) = get_initsrc_from_target(getprior(target))

function get_initsrc_from_target(target::EvaluatedMeasure)
    empirical = empiricalof(target)
    isnothing(empirical) ? get_initsrc_from_target(unevaluated(target)) : empirical
end



"""
    get_iid_sampleable_approx(target)

*BAT-internal, not part of stable public API.*

Obtain a measure from the target that can be sampled to obtain iid samples for a MCMCGlobalProposal.
"""
function get_iid_sampleable_approx end

function get_iid_sampleable_approx(target::AbstractMeasure) 
    if supports_rand(target)
        return target
    else 
        throw(ArgumentError("The target does not support iid sampling. Please provide a suitable global proposal measure."))
    end
end

get_iid_sampleable_approx(
    target::WeightedMeasure
) = get_iid_sampleable_approx(basemeasure(target))

get_iid_sampleable_approx(
    target::AbstractPosteriorMeasure
) = get_iid_sampleable_approx(getprior(target))



function bat_initval_impl(target::MeasureLike, ::InitFromTarget, context::BATContext)
    (result = _maycopy_val(first(_rand_v_for_target(target, get_initsrc_from_target(target), 1, context))),)
end

function bat_initval_impl(target::MeasureLike, n::Integer, ::InitFromTarget, context::BATContext)
    (result = _rand_v_for_target(target, get_initsrc_from_target(target), n, context),)
end


function bat_initval_impl(m::PushforwardMeasure, algorithm::InitFromTarget, context::BATContext)
    f, m_orig = gettransform(m), m.origin
    v_orig = bat_initval_impl(m_orig, algorithm, context).result
    v = f(v_orig)
    (result = v,)
end

function bat_initval_impl(m::PushforwardMeasure, n::Integer, algorithm::InitFromTarget, context::BATContext)
    f, m_orig = gettransform(m), m.origin
    vs_orig = bat_initval_impl(m_orig, n, algorithm, context).result
    vs = BAT.transform_samples(f, vs_orig)
    (result = vs,)
end


function bat_initval_impl(target::DensitySampleMeasure, ::InitFromTarget, context::BATContext)
    (result = _maycopy_val(rand(get_gencontext(_host_context(context)), target)),)
end

function bat_initval_impl(target::DensitySampleMeasure, n::Integer, ::InitFromTarget, context::BATContext)
    (result = _maycopy_val(rand(get_gencontext(_host_context(context)), target^n)),)
end


"""
    struct InitFromSamples <: InitvalAlgorithm

Generates initial values for sampling, optimization, etc. by random
resampling from a given set of samples.

Constructors:

* ```$(FUNCTIONNAME)()```
"""
struct InitFromSamples{SV<:DensitySampleVector} <: InitvalAlgorithm
    samples::SV
end
export InitFromSamples


function bat_initval_impl(target::MeasureLike, algorithm::InitFromSamples, context::BATContext)
    (result = _maycopy_val(first(_rand_v_for_target(target, algorithm.samples, 1, context))),)
end

function bat_initval_impl(target::MeasureLike, n::Integer, algorithm::InitFromSamples, context::BATContext)
    (result = _rand_v_for_target(target, algorithm.samples, n, context),)
end



"""
    struct InitFromIID <: InitvalAlgorithm

Generates initial values for sampling, optimization, etc. by direct sampling
from a given i.i.d. sampleable source.

Constructors:

* ```$(FUNCTIONNAME)()```
"""
struct InitFromIID{D<:AbstractMeasure} <: InitvalAlgorithm
    src::D
end
export InitFromIID


function bat_initval_impl(target::MeasureLike, algorithm::InitFromIID, context::BATContext)
    (result = _maycopy_val(first(_rand_v_for_target(target, algorithm.src, 1, context))),)
end

function bat_initval_impl(target::MeasureLike, n::Integer, algorithm::InitFromIID, context::BATContext)
    (result = _rand_v_for_target(target, algorithm.src, n, context),)
end



"""
    struct ExplicitInit <: InitvalAlgorithm

Uses initial values from a given vector of one or more values/variates. The
values are used in the order they appear in the vector, not randomly.

Constructors:

* ```$(FUNCTIONNAME)(; fields...)```

Fields:

$(TYPEDFIELDS)
"""
struct ExplicitInit{V<:AbstractVector} <: InitvalAlgorithm
    xs::V
end
export ExplicitInit


function bat_initval_impl(::MeasureLike, algorithm::ExplicitInit, context::BATContext)
    (result = _maycopy_val(first(algorithm.xs)),)
end

function bat_initval_impl(::MeasureLike, n::Integer, algorithm::ExplicitInit, context::BATContext)
    xs = algorithm.xs
    idxs = eachindex(xs)
    (result = _maycopy_val(xs[idxs[1:n]]),)
end


function apply_trafo_to_init(f_transform::Function, initalg::ExplicitInit)
    xs_tr = transform_samples(f_transform, initalg.xs)
    ExplicitInit(xs_tr)
end

apply_trafo_to_init(f_transform::Function, initalg::InitFromIID) = InitFromIID(pushfwd(f_transform, initalg.src))

function apply_trafo_to_init(f_transform::Function, initalg::InitFromSamples)
    # ToDo: Pass context to apply_trafo_to_init
    tmp_context = BATContext()
    transformed_smpls = bat_transform_impl(f_transform, initalg.samples, SampleTransformation(), tmp_context).result
    InitFromSamples(transformed_smpls)
end
