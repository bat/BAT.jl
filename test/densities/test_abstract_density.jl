# This file is a part of BAT.jl, licensed under the MIT License (MIT).

using BAT
using Test

using LinearAlgebra, Random, StableRNGs
using DensityInterface, ValueShapes
using ArraysOfArrays, Distributions, PDMats, StatsBase
using AutoDiffOperators
import ForwardDiff, Zygote
using JLArrays: JLArray
import GPUArraysCore, MeasureBase

# Operations on device arrays must not fall back to scalar indexing:
GPUArraysCore.allowscalar(false)


@testset "abstract_density" begin
    @testset "Zygote zero tangent" begin
        adsel = BAT.get_adselector(BATContext(ad = Zygote))

        uniform = unshaped(batmeasure(Uniform(-1, 1)))
        uniform_valgrad = valgrad_func(BAT.checked_logdensityof(uniform), adsel, [0.2])
        @test uniform_valgrad([0.2]) == (-log(2), [0.0])
    end

    @testset "checked_logdensityof" begin
        d_nan = logfuncdensity(x -> NaN)
        d_inf = logfuncdensity(x -> +Inf)

        # A NaN density at a non-finite variate means no probability mass
        # there, everything else is a model error:
        @test BAT.checked_logdensityof(d_nan, [Inf, 1.0]) == -Inf
        @test_throws BAT.EvalException BAT.checked_logdensityof(d_nan, [0.5, 1.0])
        @test_throws BAT.EvalException BAT.checked_logdensityof(d_inf, [Inf, 1.0])
        @test_throws BAT.EvalException BAT.checked_logdensityof(d_inf, [0.5, 1.0])

        # The error message shows dual numbers by their values:
        v_dual = (a = Real[ForwardDiff.Dual(0.5, 1.0)], b = 2)
        msg = sprint(showerror, BAT.EvalException(logdensityof, d_nan, v_dual, NaN))
        @test occursin("(a = [0.5], b = 2)", msg)
    end

    @testset "checked_logdensities" begin
        d_nan = logfuncdensity(x -> NaN)
        d_inf = logfuncdensity(x -> +Inf)

        # Same policy as checked_logdensityof, applied per variate:
        @test BAT.checked_logdensities(d_nan, [[Inf, 1.0], [-Inf, 2.0]]) == [-Inf, -Inf]
        @test_throws BAT.EvalException BAT.checked_logdensities(d_nan, [[Inf, 1.0], [0.5, 1.0]])
        @test_throws BAT.EvalException BAT.checked_logdensities(d_inf, [[Inf, 1.0]])

        m = unshaped(batmeasure(MvNormal([1.0, 2.0], [2.0 1.5; 1.5 3.0])))
        X = nestedview(randn(StableRNG(7), 2, 5))
        @test BAT.checked_logdensities(m, X) ≈ BAT.checked_logdensityof.(m, X)
        @test BAT.checked_logdensities(m, collect(X)) ≈ BAT.checked_logdensityof.(m, X)

        # Batches on other compute units are checked in the same way and
        # stay there:
        logd = BAT.checked_logdensities(m, nestedview(JLArray(flatview(X))))
        @test logd isa JLArray && Array(logd) ≈ BAT.checked_logdensities(m, X)
        d_inf_at = PosteriorMeasure(logfuncdensity(x -> x[1] > 2 ? Inf : 0.0), MeasureBase.StdNormal()^2)
        @test_throws BAT.EvalException BAT.checked_logdensities(d_inf_at, nestedview(JLArray([0.5 3.0; 0.1 0.2])))
        X_nonfinite = nestedview(JLArray([0.5 Inf 0.1; 1.0 2.0 0.3]))
        logd = BAT._check_density_logvals(d_nan, X_nonfinite, JLArray([0.5, NaN, -1.0]))
        @test logd isa JLArray && Array(logd) == [0.5, -Inf, -1.0]
        @test_throws BAT.EvalException BAT._check_density_logvals(d_nan, X_nonfinite, JLArray([0.5, -1.0, NaN]))
    end
end
