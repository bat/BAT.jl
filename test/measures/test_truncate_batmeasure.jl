# This file is a part of BAT.jl, licensed under the MIT License (MIT).

using BAT
using Test

using DensityInterface, MeasureBase, ValueShapes
using ArraysOfArrays, Distributions, StatsBase, IntervalSets
using LinearAlgebra: Diagonal

@testset "truncate_batmeasure" begin
    shaped_prior = distprod(
        a = truncated(Normal(), -2, 2),
        b = Exponential(),
        c = [1 2; 3 4],
        d = [-3..3, -4..4]
    )
    prior = unshaped(shaped_prior)

    likelihood = v -> (logval = 0,)

    posterior = PosteriorMeasure(likelihood, prior)

    bounds = [-1..3, 1..4, -2..2, 0..4]

    let t = truncate_batmeasure(shaped_prior, bounds), shp = varshape(shaped_prior)
        @test varshape(t) == shp
        @test logdensityof(t, shp([1, 2, 0, 3])) ≈ logdensityof(shaped_prior, shp([1, 2, 0, 3]))
        @test logdensityof(t, shp([-1.5, 2, 0, 3])) == -Inf
        a_dist, b_dist = truncated(Normal(), -2, 2), Exponential()
        @test MeasureBase.massof(t) ≈ (cdf(a_dist, 2) - cdf(a_dist, -1)) * (cdf(b_dist, 4) - cdf(b_dist, 1)) * 4/6 * 4/8
        @test all(in.(unshaped(rand(t), shp), bounds))
        @test_throws ArgumentError truncate_batmeasure(shaped_prior, bounds[1:3])
        @test truncate_batmeasure(PosteriorMeasure(likelihood, shaped_prior), bounds) isa PosteriorMeasure
    end

    let t = truncate_batmeasure(batmeasure(truncated(Exponential(), 1, 5)), [0..4])
        @test logdensityof(t, 0.5) == -Inf
        @test logdensityof(t, 2.0) ≈ logpdf(truncated(Exponential(), 1, 5), 2.0)
        @test logdensityof(t, 4.5) == -Inf
    end

    let p = distprod(a = Normal(), b = Exponential()), shp = varshape(distprod(a = Normal(), b = Exponential()))
        t = truncate_batmeasure(shp(unshaped(p)), [-1..1, 1..2])
        @test logdensityof(t, (a = 0.5, b = 1.5)) ≈ logdensityof(p, (a = 0.5, b = 1.5))
        @test logdensityof(t, (a = 0.5, b = 2.5)) == -Inf
    end

    let μ = @inferred(truncate_batmeasure(distprod(a = Normal(), b = Exponential()), [-1..1, 1..2]))
        @test logdensityof(μ, (a = 0.5, b = 1.5)) ≈ logpdf(Normal(), 0.5) + logpdf(Exponential(), 1.5)
        @test logdensityof(μ, (a = 0.5, b = 2.5)) == -Inf
    end

    let μ = truncate_batmeasure(StdUniform()^(2,2), [0.1..0.5 0.2..0.9; 0.0..1.0 0.5..2.0])
        @test size(rand(μ)) == (2, 2)
        @test MeasureBase.massof(μ) ≈ 0.4 * 0.7 * 1.0 * 0.5
        @test logdensityof(μ, [0.3 0.3; 0.5 0.7]) ≈ 0
        @test logdensityof(μ, [0.3 0.1; 0.5 0.7]) == -Inf
    end

    let d = MvNormal([0.0, 1.0], Diagonal([1.0, 4.0])), μ = truncate_batmeasure(batmeasure(d), [-1..1, 0..5])
        @test logdensityof(μ, [0.2, 1.5]) ≈ logpdf(d, [0.2, 1.5])
        @test logdensityof(μ, [2.0, 1.5]) == -Inf
        @test_throws ArgumentError truncate_batmeasure(batmeasure(MvNormal([1.0 0.5; 0.5 2.0])), [-1..1, 0..5])
    end

    @test BAT.checked_logdensityof(unshaped(truncate_batmeasure(prior, bounds)), [1, 2, 0, 3]) ≈ BAT.checked_logdensityof(unshaped(prior), [1, 2, 0, 3])
    @test BAT.checked_logdensityof(truncate_batmeasure(prior, bounds), varshape(prior)([1, 2, 0, 3])) ≈ BAT.checked_logdensityof(prior, varshape(prior)([1, 2, 0, 3]))
    @test varshape(truncate_batmeasure(prior, bounds)) == varshape(prior)

    @test truncate_batmeasure(posterior, bounds) isa PosteriorMeasure

    let μ = batmeasure(Normal()), t = truncate_batmeasure(μ, [-1..2])
        @test logdensityof(t, 0.5) ≈ logdensityof(μ, 0.5)
        @test logdensityof(t, 3.0) == -Inf
        @test MeasureBase.massof(t) ≈ cdf(Normal(), 2) - cdf(Normal(), -1)
        @test truncate_batmeasure(PosteriorMeasure(likelihood, Normal()), [-1..2]) isa PosteriorMeasure
        @test_throws ArgumentError truncate_batmeasure(μ, [-1..2, 0..1])
    end

    trunc_pstr = truncate_batmeasure(posterior, bounds)
    @test @inferred(BAT.checked_logdensityof(unshaped(trunc_pstr), [1, 2, 0, 3])) ≈ BAT.checked_logdensityof(unshaped(posterior), [1, 2, 0, 3])
    @test @inferred(BAT.checked_logdensityof(unshaped(trunc_pstr), [-1, -1, -1, -1])) ≈ -Inf
    @test varshape(trunc_pstr) == varshape(posterior)

    let
        s = bat_sample(trunc_pstr, TransformedMCMC(proposal = RandomWalk(), pretransform = DoNotTransform(), nsteps = 10^5)).result
        s_flat = flatview(unshaped.(s))
        @test all(minimum.(bounds) .< minimum(s_flat))
        @test all(maximum.(bounds) .> maximum(s_flat))
        cov_est = cov(unshaped.(s))
        @test isapprox(cov_est[1,1], var(truncated(Normal(), -1, 2)), rtol = 0.05)
        @test isapprox(cov_est[4,4], var(Uniform(0, 4)), rtol = 0.05)
    end
end
