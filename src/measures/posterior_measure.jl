# This file is a part of BAT.jl, licensed under the MIT License (MIT).


"""
    abstract type AbstractPosteriorMeasure <: AbstractMeasure end

Abstract type for posterior probability densities.
"""
abstract type AbstractPosteriorMeasure <: AbstractMeasure end
export AbstractPosteriorMeasure

# Structurally a posterior is the prior weighted by the likelihood, like
# `mintegrate_exp(likelihood, prior)`:
MeasureBase.basemeasure(m::AbstractPosteriorMeasure) = getprior(m)
MeasureBase.logdensity_def(m::AbstractPosteriorMeasure, v) = logdensityof(getlikelihood(m), v)
MeasureBase.insupportof(m::AbstractPosteriorMeasure, v) = insupportof(getprior(m), v)
MeasureBase.getdof(m::AbstractPosteriorMeasure) = MeasureBase.getdof(getprior(m))
MeasureBase.mspace_flatsize(m::AbstractPosteriorMeasure) = MeasureBase.mspace_flatsize(getprior(m))
MeasureBase.testvalue(::Type{T}, m::AbstractPosteriorMeasure) where {T} = testvalue(T, getprior(m))

supports_rand(::AbstractPosteriorMeasure) = false

"""
    BAT._bat_weightedmeasure(logweight::Real, m::AbstractMeasure)

*BAT-internal, not part of stable public API.*

Reweight `m` by `exp(logweight)`, like `MeasureBase.weightedmeasure`, but
preserving BAT's measure structures: reweighting a posterior rescales its
likelihood, so that the result is a posterior measure again.
"""
_bat_weightedmeasure(logweight::Real, m::AbstractMeasure) = weightedmeasure(logweight, m)

function _bat_weightedmeasure(logweight::Real, m::AbstractPosteriorMeasure)
    likelihood, prior = getlikelihood(m), getprior(m)
    new_likelihood = logfuncdensity(ffcomp(Base.Fix2(+, logweight), logdensityof(likelihood)))
    PosteriorMeasure(new_likelihood, prior)
end



"""
    getlikelihood(posterior::AbstractPosteriorMeasure)::BATDensity

*BAT-internal, not part of stable public API.*

The likelihood density of `posterior`. The likelihood may or may not be
normalized.
"""
function getlikelihood end


"""
    getprior(posterior::AbstractPosteriorMeasure)::AbstractMeasure

*BAT-internal, not part of stable public API.*

The prior density of `posterior`. The prior may or may not be normalized.
"""
function getprior end


# Don't evaluate the likelihood where the prior density is zero: algorithms
# explore the variate space beyond the domain of definition of the likelihood
# (as long as the prior is chosen correctly).
function MeasureBase.logdensityof_impl(density::AbstractPosteriorMeasure, v)
    _posterior_logval(getlikelihood(density), logdensityof(getprior(density), v), v)
end

# The prior is evaluated for the whole batch at once, the likelihood variate
# by variate (it has no batched form) and only where the prior is nonzero:
function MeasureBase.batched_logdensityof_impl(density::AbstractPosteriorMeasure, X::AbstractArray{<:Number})
    _posterior_logvals(getlikelihood(density), logdensities(getprior(density), X), X)
end

_posterior_logvals(likelihood, prior_logval::Real, x) = _posterior_logval(likelihood, prior_logval, x)

function _posterior_logvals(likelihood, prior_logvals::AbstractArray{<:Real}, X::AbstractArray{<:Number})
    vs = _variate_slices(X, Val(ndims(X) - ndims(prior_logvals)))
    # Array-of-views broadcast styles can force a host loop. Index those
    # views inside the broadcast selected by the density-value storage.
    broadcast(_PosteriorLogvalAt(likelihood, vs), prior_logvals, LinearIndices(prior_logvals))
end

struct _PosteriorLogvalAt{L,V}
    likelihood::L
    variates::V
end
Adapt.adapt_structure(to, f::_PosteriorLogvalAt) = _PosteriorLogvalAt(_adapt_density(to, f.likelihood), Adapt.adapt(to, f.variates))
(f::_PosteriorLogvalAt)(prior_logval, i) =
    _posterior_logval(f.likelihood, prior_logval, f.variates[i])

_variate_slices(X::AbstractArray, ::Val{0}) = X
_variate_slices(X::AbstractArray, n::Val) = sliced(X, n)

function _posterior_logval(likelihood, raw_prior_logval::Real, v)
    T = typeof(raw_prior_logval)
    U = density_valtype(likelihood, v)
    R = promote_type(T, U)

    prior_logval = convert_density_value(R, raw_prior_logval)

    if !is_log_zero(prior_logval, R)
        likelihood_logval = logdensityof(likelihood, v)
        convert_density_value(R, likelihood_logval + prior_logval)
    else
        convert_density_value(R, log_zero_density(T))
    end
end


function checked_logdensityof(density::AbstractPosteriorMeasure, v::Any)
    likelihood, prior = getlikelihood(density), getprior(density)

    raw_prior_logval = checked_logdensityof(prior, v)

    T = typeof(raw_prior_logval)
    U = density_valtype(likelihood, v)
    R = promote_type(T, U)

    prior_logval = convert_density_value(R, raw_prior_logval)

    # Don't evaluate likelihood if prior probability is zero. Prevents
    # failures when algorithms try to explore parameter space outside of
    # definition of likelihood (as long as prior is chosen correctly).
    if !is_log_zero(prior_logval, R)
        likelihood_logval = checked_logdensityof(getlikelihood(density), v)
        convert_density_value(R, likelihood_logval + prior_logval)
    else
        convert_density_value(R, log_zero_density(T))
    end
end


"""
    struct PosteriorMeasure{Li,Pr<:AbstractMeasure} <: AbstractPosteriorMeasure

A representation of a PosteriorMeasure, based a likelihood and prior.
Likelihood and prior be accessed via

```julia
getlikelihood(posterior::PosteriorMeasure)::Li
getprior(posterior::PosteriorMeasure)::Pr
```

Constructors:

* ```PosteriorMeasure(likelihood, prior)```
* ```PosteriorMeasure{T<:Real}(likelihood, prior)```

Fields:

$(TYPEDFIELDS)
"""
struct PosteriorMeasure{L,P<:AbstractMeasure} <: AbstractPosteriorMeasure
    likelihood::L
    prior::P

    PosteriorMeasure{L,P}(likelihood, prior) where {L,P<:AbstractMeasure} = new{L,P}(likelihood, prior)
end
Adapt.adapt_structure(to, m::PosteriorMeasure) = PosteriorMeasure(_adapt_density(to, m.likelihood), Adapt.adapt(to, m.prior))

export PosteriorMeasure

_convert_likelihood(likelihood, ::IsDensity) = likelihood
_convert_likelihood(::Any, ::HasDensity) = throw(ArgumentError("Likelihood must be a density, not like a measure that has a density."))

# A composed function or function chain that ends in a density is a
# transformed likelihood, the transform gets precomposed to keep evaluation
# in log space:
function _convert_likelihood(f_likelihood, ::NoDensity)
    r = _split_density_transform(f_likelihood)
    isnothing(r) ? logfuncdensity(ffcomp(logvalof, f_likelihood)) : _precompose_density(r[1], r[2])
end

# Returns (density, transform) or nothing:
_split_density_transform(::Any) = nothing

function _split_density_transform(fg::ComposedFunction)
    maybe_ℒ = fg.outer
    if DensityKind(maybe_ℒ) isa IsDensity
        (maybe_ℒ, fg.inner)
    else
        r = _split_density_transform(maybe_ℒ)
        isnothing(r) ? nothing : (r[1], ffcomp(r[2], fg.inner))
    end
end

function _split_density_transform(fc::FunctionChain{<:Tuple})
    fs = fchainfs(fc)
    maybe_ℒ = last(fs)
    g = ffchain(Base.front(fs)...)
    if DensityKind(maybe_ℒ) isa IsDensity
        (maybe_ℒ, g)
    else
        r = _split_density_transform(maybe_ℒ)
        isnothing(r) ? nothing : (r[1], ffcomp(r[2], g))
    end
end

function PosteriorMeasure(
    likelihood::Any, prior::Union{AbstractMeasure,Distribution,NamedTuple}
)
    li = _convert_likelihood(likelihood, DensityKind(likelihood))
    pr = batmeasure(prior)
    L = typeof(li); P = typeof(pr);
    PosteriorMeasure{L,P}(li, pr)
end


PosteriorMeasure(μ::DensityMeasure) = PosteriorMeasure(μ.f, basemeasure(μ))


getlikelihood(posterior::PosteriorMeasure) = posterior.likelihood

getprior(posterior::PosteriorMeasure) = posterior.prior

has_uhc_support(posterior::PosteriorMeasure) = has_uhc_support(getprior(posterior))

ValueShapes.varshape(posterior::PosteriorMeasure) = varshape(getprior(posterior))

ValueShapes.unshaped(posterior::PosteriorMeasure) = _unshaped_with(posterior, varshape(posterior))

# ToDo: Check size:
_unshaped_with(posterior::PosteriorMeasure, ::ArrayShape{<:Real,1}) = posterior

function _unshaped_with(posterior::PosteriorMeasure, shp::AbstractValueShape)
    li, pr = getlikelihood(posterior), getprior(posterior)
    PosteriorMeasure(_precompose_density(li, shp), unshaped(pr, shp))
end


function (shape::AbstractValueShape)(posterior::PosteriorMeasure)
    li, pr = getlikelihood(posterior), getprior(posterior)
    PosteriorMeasure(_precompose_density(li, inverse(shape)), shape(pr))
end
