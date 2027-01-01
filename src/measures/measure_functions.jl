# This file is a part of BAT.jl, licensed under the MIT License (MIT).

"""
    distprod(;a = some_dist, b = some_other_dist, ...)
    distprod(();a = some_dist, b = some_other_dist, ...))
    distprod([dist1, dist2, dist2, ...])

Generate a product measure, with either NamedTuples or arrays as variates.

Marginals can be measures, distributions, intervals (taken as uniform
distributions), named tuples of these and arrays of measures, distributions
or intervals. All other values are taken to be constants, they become
`MeasureBase.Dirac` marginals.
"""
function distprod end
export distprod

@inline distprod(ds::NamedTuple) = productmeasure(map(_marginal_measure, ds))
@inline distprod(;kwargs...) = distprod(values(kwargs))
@inline distprod(Ds::AbstractArray) = productmeasure(map(_marginal_measure, Ds))

@inline _marginal_measure(m::Union{AbstractMeasure,Distribution,NamedTuple}) = batmeasure(m)
@inline _marginal_measure(s::IntervalSets.AbstractInterval) = batmeasure(Uniform(minimum(s), maximum(s)))
@inline _marginal_measure(ms::AbstractArray{<:Union{AbstractMeasure,Distribution,IntervalSets.AbstractInterval}}) = productmeasure(map(_marginal_measure, ms))
@inline _marginal_measure(x::ConstValueShape) = MeasureBase.Dirac(x.value)
@inline _marginal_measure(x) = MeasureBase.Dirac(x)


"""
    lbqintegral(integrand, measure)
    lbqintegral(likelihood, prior)

Returns an object that represents the Lebesgue integral over a function
in respect to s reference measure. It is also the non-normalized
posterior measure that results from integrating the likelihood of
a given observation in respect to a prior measure.

!!! warning
    Deprecated, use `MeasureBase.mintegrate` resp.
    `MeasureBase.mintegrate_exp` instead.
"""
function lbqintegral end
export lbqintegral

@noinline function lbqintegral(integrand, measure)
    Base.depwarn("`lbqintegral(integrand, measure)` is deprecated, use `mintegrate(integrand, batmeasure(measure))` (resp. `mintegrate_exp` for a log-density function) instead.", :lbqintegral)
    PosteriorMeasure(integrand, batmeasure(measure))
end


"""
    distbind(f_k, dist, ::typeof(merge))

Performs a generalized monadic bind, in the functional programming sense,
with a transition kernel `f_k`, a distribution `dist`, using `merge` to
control the type of "flattening".

!!! warning
    Deprecated, use `MeasureBase.mbind` instead.
"""
function distbind end
export distbind

@noinline function distbind(f_k, dist::Union{AbstractMeasure,Distribution}, f_c::Union{typeof(merge),typeof(vcat)})
    Base.depwarn("`distbind(f_k, dist, f_c)` is deprecated, use `mbind(f_k, batmeasure(dist), f_c)` instead.", :distbind)
    μ = batmeasure(dist)
    _check_distbind_args(varshape(μ), f_c)
    mbind(ffcomp(batmeasure, f_k), μ, f_c)
end

_check_distbind_args(shp::AbstractValueShape, ::typeof(merge)) = @argcheck shp isa Union{NamedTupleShape,ConstValueShape{<:NamedTuple}}
_check_distbind_args(shp::AbstractValueShape, ::typeof(vcat)) = @argcheck shp isa Union{ScalarShape,ArrayShape{<:Any,1},ConstValueShape{<:Union{Real,AbstractVector}}}


# ToDo: Replace try/catch-on-MethodError in the fallbacks below with a
# trait-based mechanism?
function _cov_with_fallback(d::UnivariateDistribution, n::Integer)
    try
        return Matrix(Diagonal(fill(var(d), n)))
    catch err
        if err isa MethodError
            rng = _bat_determ_rng()
            T = float(eltype(rand(rng, d)))
            C = fill(T(NaN), n, n)
            C[:] = Diagonal(fill(var(VectorOfSimilarVectors(rand(rng, d, 10^5))),n))
            return C
        else
            throw(err)
        end
    end
end

function _cov_with_fallback(d::MultivariateDistribution, n::Integer)
    try
        return cov(d)
    catch err
        if err isa MethodError
            rng = _bat_determ_rng()
            T = float(eltype(rand(rng, d)))
            C = fill(T(NaN), n, n)
            C[:] = cov(VectorOfSimilarVectors(rand(rng, d, 10^5)))
            return C
        else
            throw(err)
        end
    end
end

_approx_cov(target::Distribution, n) = _cov_with_fallback(target, n)
_approx_cov(target::AsMeasure{<:Distribution}, n) = _cov_with_fallback(convert(Distribution, target), n)
_approx_cov(target::AbstractPosteriorMeasure, n) = _approx_cov(getprior(target), n)
_approx_cov(target::WeightedMeasure, n) = _approx_cov(basemeasure(target), n)
_approx_cov(target::AbstractMeasure, n) = cov(_flat_rand(target, 10^5), dims = 2)

# Random variates of `target` in flat standard-variate layout, one column per variate:
_flat_rand(target::AbstractMeasure, n::Integer) = flatbatch(_own_batch(rand(_bat_determ_rng(), target^n), target))



function _mean_with_fallback(d::UnivariateDistribution, n::Integer)
    try
        return fill(mean(d), n)
    catch err
        if err isa MethodError
            rng = _bat_determ_rng()
            T = float(eltype(rand(rng, d)))
            m = fill(T(NaN), n)
            m[:] = fill(mean(VectorOfSimilarVectors(rand(rng, d, 10^5))), n)
            return m
        else
            throw(err)
        end
    end
end

function _mean_with_fallback(d::MultivariateDistribution, n::Integer)
    try
        return mean(d)
    catch err
        if err isa MethodError
            rng = _bat_determ_rng()
            T = float(eltype(rand(rng, d)))
            m = fill(T(NaN), n)
            m[:] = mean(VectorOfSimilarVectors(rand(rng, d, 10^5)))
            return m
        else
            throw(err)
        end
    end
end

_approx_mean(target::Distribution, n) = _mean_with_fallback(target, n)
_approx_mean(target::AsMeasure{<:Distribution}, n) = _mean_with_fallback(convert(Distribution, target), n)
_approx_mean(target::AbstractPosteriorMeasure, n) = _approx_mean(getprior(target), n)
_approx_mean(target::WeightedMeasure, n) = _approx_mean(basemeasure(target), n)
_approx_mean(target::AbstractMeasure, n) = vec(mean(_flat_rand(target, 10^5), dims = 2))
