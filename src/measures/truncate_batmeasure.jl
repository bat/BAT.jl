# This file is a part of BAT.jl, licensed under the MIT License (MIT).


"""
    BAT.truncate_batmeasure(density::AbstractMeasure, bounds::AbstractArray{<:Interval})::AbstractMeasure

*Experimental feature, not part of stable public API.*

Truncate `density` to `bounds`, the resulting density will be effectively
zero outside of those bounds. In contrast `Distributions.truncated`,
`truncate_batmeasure` does *not* renormalize the density.

`bounds` holds one interval per free parameter of `density`, in the order of
its flat variates (see `ValueShapes.unshaped`).

Measures with scalar variates are truncated via MeasureBase's `truncate`,
product measures are truncated marginal by marginal. Posterior measures are
truncated via their priors.
"""
function truncate_batmeasure end
export truncate_batmeasure


function truncate_batmeasure(density::AbstractPosteriorMeasure, bounds::AbstractArray{<:Interval})
    PosteriorMeasure(getlikelihood(density), truncate_batmeasure(getprior(density), bounds))
end

truncate_batmeasure(m::AbstractMeasure, bounds::AbstractArray{<:Interval}) = _truncate_scalar_measure(m, bounds)

function _truncate_scalar_measure(m::AbstractMeasure, bounds::AbstractArray{<:Interval})
    length(bounds) == 1 || throw(ArgumentError("truncate_batmeasure supports measures with scalar variates and products of such measures, but got a measure of type $(nameof(typeof(m))) and $(length(bounds)) bounds"))
    truncate(m, only(bounds))
end

function truncate_batmeasure(m::MeasureBase.Dirac, bounds::AbstractArray{<:Interval})
    isempty(bounds) || throw(ArgumentError("A Dirac measure has no free parameters, but got $(length(bounds)) bounds for it"))
    return m
end

function truncate_batmeasure(m::WeightedMeasure, bounds::AbstractArray{<:Interval})
    weightedmeasure(m.logweight, truncate_batmeasure(basemeasure(m), bounds))
end

function truncate_batmeasure(m::MeasureBase.AbstractProductMeasure, bounds::AbstractArray{<:Interval})
    productmeasure(_truncate_marginals(marginals(m), bounds))
end

function _truncate_marginals(ms::NamedTuple{names}, bounds::AbstractArray{<:Interval}) where names
    NamedTuple{names}(_truncate_marginals(values(ms), bounds))
end

function _truncate_marginals(ms::Union{Tuple,AbstractArray}, bounds::AbstractArray{<:Interval})
    ns = map(m -> totalndof(varshape(m)), ms)
    n_total = sum(ns; init = 0)
    length(bounds) == n_total || throw(ArgumentError("truncate_batmeasure got $(length(bounds)) bounds for a product measure with $n_total free parameters"))
    i0 = firstindex(bounds)
    map((m, n, stop) -> truncate_batmeasure(m, view(bounds, (i0 + stop - n):(i0 + stop - 1))), ms, ns, accumulate(+, ns))
end


# A multivariate normal distribution with diagonal covariance is a product
# of normal distributions:
function truncate_batmeasure(m::AsMeasure{<:DiagNormal}, bounds::AbstractArray{<:Interval})
    marginal_dists = Normal.(mean(m), sqrt.(var(m)))
    truncate_batmeasure(productmeasure(map(asmeasure, marginal_dists)), bounds)
end

# Shaping and unshaping change only the shape of the variates, not their values:
function truncate_batmeasure(m::PushforwardMeasure, bounds::AbstractArray{<:Interval})
    f = gettransform(m)
    _is_reshaping(f) ? pushfwd(f, truncate_batmeasure(m.origin, bounds)) : _truncate_scalar_measure(m, bounds)
end

# Functions that change the shape of a variate, but not its flat components:
_is_reshaping(::Any) = false
_is_reshaping(::Union{AbstractValueShape,Base.Fix2{typeof(unshaped)}}) = true
_is_reshaping(f::FunctionChain) = all(_is_reshaping, fchainfs(f))
