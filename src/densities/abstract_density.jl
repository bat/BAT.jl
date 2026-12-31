# This file is a part of BAT.jl, licensed under the MIT License (MIT).


abstract type BATDensity end
@inline DensityInterface.DensityKind(::BATDensity) = IsDensity()


_get_model(likelihood::Likelihood) = likelihood.k
_get_observation(likelihood::Likelihood) = likelihood.x

const _SimpleLikelihood = DensityInterface.LogFuncDensity{<:ComposedFunction{<:Base.Fix2{typeof(logdensityof),<:Any},<:Any}}
_get_model(likelihood::_SimpleLikelihood) = likelihood._log_f.inner
_get_observation(likelihood::_SimpleLikelihood) = likelihood._log_f.outer.x

_precompose_density(likelihood::Likelihood, g) = likelihoodof(ffcomp(_get_model(likelihood), g), _get_observation(likelihood))

function _precompose_density(density, g)
    @argcheck DensityKind(density) isa IsDensity
    logfuncdensity(ffcomp(logdensityof(density), g))
end


"""
    struct EvalException <: Exception

*Experimental feature, not part of stable public API.*

Constructors:

* ```$(FUNCTIONNAME)(func::Function, measure, v::Any, ret::Any)```

Fields:

$(TYPEDFIELDS)
"""
struct EvalException{F<:Function,D,V,C} <: Exception
    "Density evaluation function that failed."
    func::F

    "Density being evaluated."
    measure::D

    "Variate at which the evaluation of `measure` (applying `f` to `d` at `v`) failed."
    v::V

    "Cause of failure, either the invalid return value of `f` on `d` at `v`, or another expection (on rethrow)."
    ret::C
end

function Base.showerror(io::IO, err::EvalException)
    print(io, "Density evaluation with $(err.func) failed at ")
    show(io, value_for_msg(err.v))
    if err.ret isa Exception
        print(io, " due to exception ")
        showerror(io, err.ret)
    else
        print(io, ", must not evaluate to ")
        show(io, value_for_msg(err.ret))
    end
    print(io, ", measure is ")
    show(io, err.measure)
end


"""
    checked_logdensityof(measure::AbstractMeasure, v::Any, T::Type{<:Real})

*BAT-internal, not part of stable public API.*

Evaluates the measure's log-density value via `DensityInterface.logdensityof`
and performs additional checks.

Throws a `BAT.EvalException` on any of these conditions:

* The variate shape of `measure` (if known) does not match the shape of `v`.
* The return value of `DensityInterface.logdensityof` is `NaN`.
* The return value of `DensityInterface.logdensityof` is an equivalent of positive
  infinity.
"""
function checked_logdensityof end

@inline checked_logdensityof(target) = Base.Fix1(checked_logdensityof, target)

@inline DensityInterface.logfuncdensity(f::Base.Fix1{typeof(checked_logdensityof)}) = f.x

function checked_logdensityof(target, v)
    logval = try
        logdensityof(target, v)
    catch err
        @rethrow_logged EvalException(logdensityof, target, v, err)
    end

    return _check_density_logval(target, v, logval)
end

ZygoteRules.@adjoint checked_logdensityof(target, v) = begin
    check_variate(varshape(target), v)
    raw_logval, back = try
        ZygoteRules.pullback(logdensityof(target), v)
    catch err
        @rethrow_logged EvalException(logdensityof, target, v, err)
    end
    logval = _check_density_logval(target, v, raw_logval)
    function eval_logval_pullback(logval::Real)
        tangents = back(logval)
        tangent = isnothing(tangents) ? nothing : first(tangents)
        (nothing, isnothing(tangent) && v isa AbstractArray{<:Real} ? zero(v) : tangent)
    end
    (logval, eval_logval_pullback)
end

"""
    checked_logdensities(measure, X::AbstractVector)

*BAT-internal, not part of stable public API.*

Batched counterpart of [`checked_logdensityof`](@ref): evaluates the
log-densities of `measure` over the batch of variates `X` with
`MeasureBase.logdensities` and applies the same checks to each result.

The batch is evaluated without any checks, the results are inspected
afterwards, so the evaluation itself stays a single fusable operation.
"""
function checked_logdensities(target, X::AbstractVector)
    return _check_density_logvals(target, X, _batch_logdensities(target, X))
end

# Measures evaluate the whole batch at once, other densities have no batched
# API and are mapped over it:
_batch_logdensities(target::AbstractMeasure, X::AbstractVector) = logdensities(target, X)
_batch_logdensities(target, X::AbstractVector) = map(logdensityof(target), X)

function _check_density_logvals(target, X, logvals::AbstractVector{<:Real})
    any(_invalid_density_logval, logvals) || return logvals
    cunit = get_compute_unit(logvals)
    _is_device_unit(cunit) || return map((v, logval) -> _check_density_logval(target, v, logval), X, logvals)
    # A batch on another compute unit costs a single synchronization as long
    # as its values are valid. The host deals with the others:
    return adapt(cunit, _check_density_logvals(target, adapt(Array, X), adapt(Array, logvals)))
end

function _check_density_logval(target, v, logval::RealNum)
    invalid = _invalid_density_logval(logval)
    invalid === false && return logval
    # Algorithms explore the variate space, and MeasureBase's densities
    # are NaN at non-finite variates rather than undefined. That is not a
    # model error, such a variate simply carries no probability mass. A
    # density of +Inf remains one, wherever it occurs:
    massless = isnan(logval) & _nonfinite_variate(v)
    # Traced code can't throw for a value, invalid values stay in its result:
    invalid === true && massless === false && @throw_logged(EvalException(logdensityof, target, v, logval))
    return ifelse(massless, log_zero_density(typeof(logval)), logval)
end

# NaN and +Inf, branch-free (comparisons with NaN are false):
@inline _invalid_density_logval(logval::RealNum) = !(logval < float(typeof(logval))(+Inf))

_nonfinite_variate(x::RealNum) = !isfinite(x)
_nonfinite_variate(x::AbstractArray{<:RealNum}) = !all(isfinite, x)
_nonfinite_variate(x::Union{Tuple,NamedTuple}) = mapreduce(_nonfinite_variate, |, values(x); init = false)
_nonfinite_variate(x::ShapedAsNT) = _nonfinite_variate(unshaped(x))
_nonfinite_variate(::Any) = false

function ChainRulesCore.rrule(::typeof(_check_density_logval), target, v::Any, logval::Real)
    return _check_density_logval(target, v, logval), _check_density_logval_pullback
end
_check_density_logval_pullback(Δ::Any) = (NoTangent(), NoTangent(), ZeroTangent(), Δ)



value_for_msg(v) = v
# Strip dual numbers to make errors more readable:
value_for_msg(v::ForwardDiff.Dual) = ForwardDiff.value(v)
value_for_msg(v::AbstractArray) = value_for_msg.(v)
value_for_msg(v::NamedTuple) = map(value_for_msg, v)


"""
    BAT.log_zero_density(T::Type{<:Real})

*BAT-internal, not part of stable public API.*

log-density value to assume for regions of implicit zero density, e.g.
outside of variate/parameter bounds/support.

Returns an equivalent of negative infinity.
"""
log_zero_density(T::Type{<:RealNum}) = float(T)(-Inf)


"""
    BAT.is_log_zero(x::Real, T::Type = typeof(x)}

*BAT-internal, not part of stable public API.*

Check if x is an equivalent of log of zero, resp. negative infinity,
in respect to type `T`.
"""
function is_log_zero end

function is_log_zero(x::RealNum, T::Type{<:RealNum} = typeof(x))
    U = typeof(x)

    FT = float(T)
    FU = float(U)

    x_notnan = !isnan(x)
    x_isinf = !isfinite(x)
    x_isneg = x < zero(x)
    x_notgt1 = !(x > log_zero_density(FT))
    x_notgt2 = !(x > log_zero_density(FU))
    x_iseq1 = x == log_zero_density(FT)
    x_iseq2 = x == log_zero_density(FU)

    x_notnan & ((x_isinf & x_isneg) | x_notgt1 | x_notgt2 | x_iseq1 | x_iseq2)
end

is_log_zero(x::RealNum, T::Type) = is_log_zero(x, typeof(x))


@inline function density_valtype(target::T, v::U) where {T,U}
    Core.Compiler.return_type(logdensityof, Tuple{T,U})
end

function ChainRulesCore.rrule(::typeof(density_valtype), target, v)
    result = density_valtype(target, v)
    _density_valtype_pullback(::Any) = (NoTangent(), NoTangent(), ZeroTangent())
    return result, _density_valtype_pullback
end


convert_density_value(::Type{T}, dval) where {T<:RealNum} = convert(T, dval)::T
convert_density_value(::Type, dval) = dval
