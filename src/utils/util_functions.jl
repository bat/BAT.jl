# This file is a part of BAT.jl, licensed under the MIT License (MIT).


@inline nop_func(x...) = nothing


"""
    const BAT.RealNum = Number

*BAT-internal, not part of stable public API.*

Stands for `Real` in the signatures of code that also has to accept numbers
that represent real numbers without being subtypes of `Real`, like the
numbers of traced code.
"""
const RealNum = Number


# `cond ? f_true() : f_false()` for a plain `Bool`, so the value that is not
# selected is never computed. Other conditions (in traced code) can only
# select between both values:
@inline _lazy_ifelse(cond::Bool, f_true::F, f_false::G) where {F,G} = cond ? f_true() : f_false()
@inline _lazy_ifelse(cond, f_true::F, f_false::G) where {F,G} = ifelse(cond, promote(f_true(), f_false())...)


# Whether data on `cunit` needs code that runs on compute units other than
# the host. Data that is independent of the compute unit, like static arrays,
# doesn't:
_is_device_unit(cunit::AbstractComputeUnit) = !is_host_unit(cunit)
_is_device_unit(::ComputeUnitIndependent) = false


struct CombinedCallback{N,Fs<:NTuple{N,Function}} <: Function
    fs::Fs
end


function Base.show(io::IO, f::CombinedCallback)
    print(io, Base.typename(typeof(f)).name, "(")
    show(io, f.fs)
    print(io, ")")
end

function Base.show(io::IO, M::MIME"text/plain", f::CombinedCallback)
    print(io, Base.typename(typeof(f)).name, "(")
    show(io, M, f.fs)
    print(io, ")")
end


@inline _run_callbacks(fs::NTuple{0,Function}, args...; kwargs...) = nothing

@inline function _run_callbacks(fs::NTuple{1,Function}, args...; kwargs...)
    first(fs)(args...; kwargs...)
    nothing
end

@inline function _run_callbacks(fs::NTuple{N,Function}, args...; kwargs...) where N
    first(fs)(args...; kwargs...)
    _run_callbacks(Base.tail(fs), args...; kwargs...)
    nothing
end

@inline (f::CombinedCallback)(args...; kwargs...) = _run_callbacks(f.fs, args...; kwargs...)


combine_callbacks(::typeof(nop_func), f::Function) = f
combine_callbacks(f::Function, ::typeof(nop_func)) = f
combine_callbacks(::typeof(nop_func), ::typeof(nop_func)) = nop_func
combine_callbacks(::typeof(nop_func), g::CombinedCallback) = g
combine_callbacks(f::CombinedCallback, ::typeof(nop_func)) = f

combine_callbacks(f::Function, g::Function) = CombinedCallback((f, g))
combine_callbacks(f::CombinedCallback, g::Function) = CombinedCallback((f.fs..., g))
combine_callbacks(f::Function, g::CombinedCallback) = CombinedCallback((f, g.fs...))
combine_callbacks(f::CombinedCallback, g::CombinedCallback) = CombinedCallback((f.fs..., g.fs...))



isneginf(x) = isinf(x) && x < 0 
isposinf(x) = isinf(x) && x > 0 

isapproxzero(x::T) where T<:Real = x ≈ zero(T)
isapproxzero(A::AbstractArray) = all(isapproxzero, A)

isapproxone(x::T) where T<:Real = x ≈ one(T)
isapproxone(A::AbstractArray) = all(isapproxone, A)


@inline function _lfloat(x::T) where T
    U = _lfloat(T)
    return convert(U, x)::U
end

_lfloat(::Type{T}) where T = float(T)
_lfloat(::Type{<:Integer}) = Float32


@inline choose_something(a, b, c, xs...) = choose_something(choose_something(a, b), c, xs...)
@inline choose_something(a, ::Any) = a
@inline choose_something(::Nothing, b) = b
@inline choose_something(::Missing, b) = b
@inline choose_something(::Nothing, ::Nothing) = nothing
@inline choose_something(::Missing, ::Missing) = missing
@inline choose_something(::Missing, ::Nothing) = throw(ArgumentError("Can't choose between missing and nothing."))
@inline choose_something(::Nothing, ::Missing) = throw(ArgumentError("Can't choose between nothing and missing."))
@inline choose_something(::MeasureBase.NoDOF, b) = b
@inline choose_something(::MeasureBase.AbstractUnknownMass, b) = b
@inline choose_something(a::MeasureBase.UnknownFiniteMass, ::MeasureBase.UnknownMass) = a


function should_log_progress_now(start_time::Real, last_log_time::Real)
    current_time = time()
    elapsed_time = current_time - start_time
    logging_interval = 5 * round(log2(elapsed_time/60 + 1) + 1)
    should_log = current_time - last_log_time > logging_interval
    return (should_log, should_log ? current_time : last_log_time, elapsed_time)
end


# Branch-free for SIMD/GPU compatibility. Unlike max/abs-based formulations
# the selected expressions are smooth, so AD yields correct derivatives even
# at x == y:
function _logaddexp(a::Real, b::Real)
    x, y = promote(a, b)
    m = ifelse(x > y, x, y)
    d = ifelse(x > y, y - x, x - y)
    return ifelse(isfinite(m), m + log1p(exp(d)), m)
end
