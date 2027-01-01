# This file is a part of BAT.jl, licensed under the MIT License (MIT).

using BAT
using Test

using Distributions, StatsBase, ValueShapes, LinearAlgebra, ArraysOfArrays
using FillArrays: Fill
using EmpiricalDistributions: UvBinnedDist, MvBinnedDist

using BAT: MarginalDist, get_bin_centers, find_marginalmodes, asindex, bat_marginalize, calculate_levels

@testset "MarginalDist" begin
    prior = distprod(
        θ = MvNormal(zeros(2), [1.0 0.5; 0.5 2.0]),
        ϕ = Normal(1, 0.2)
    )

    context = BATContext()
    shaped_samples = bat_sample(prior, IIDSampling(nsamples = 10^4), context).result
    unshaped_samples = BAT.unshaped.(shaped_samples)

    @testset "asindex" begin
        @test asindex(varshape(prior), :θ) == [1, 2]
        @test asindex(varshape(prior), :ϕ) == 3

        @test asindex(shaped_samples, :ϕ) == 3
        @test asindex(shaped_samples, 3) == 3

        @test_throws ArgumentError asindex(unshaped_samples, :ϕ)
        @test asindex(unshaped_samples, 3) == 3
    end

    @testset "from samples" begin
        marg = MarginalDist(shaped_samples, :ϕ, bins = 40)
        @test marg isa MarginalDist
        @test marg.dist isa UvBinnedDist
        @test isapprox(mean(marg.dist), 1, atol = 0.05)

        @test MarginalDist(shaped_samples, 3, bins = 40).dist isa UvBinnedDist
        @test MarginalDist(unshaped_samples, 3, bins = 40).dist isa UvBinnedDist
        @test_throws ArgumentError MarginalDist(unshaped_samples, :ϕ)

        marg_2d = MarginalDist(unshaped_samples, (1, 2), bins = (30, 30))
        @test marg_2d isa MarginalDist
        @test marg_2d.dist isa MvBinnedDist
        @test isapprox(mean(marg_2d.dist), [0, 0], atol = 0.1)

        low_weight_samples = DensitySampleVector(
            [[0.0], [1.0e15], [1.0], [2.0]], zeros(4);
            weight = [1.0, 1.0e-6, 5.0e-6, 1.0],
        )
        filtered = MarginalDist(low_weight_samples, 1; bins = 4, filter = true)
        @test maximum(abs, only(get_bin_centers(filtered))) < 10

        # Non-1-based flat storage selects by position among the free parameters:
        offset_data = VectorOfSimilarVectors(view([0.0 0.0; 10.0 30.0; 20.0 40.0], Base.IdentityUnitRange(2:3), :))
        offset_samples = DensitySampleVector(offset_data, zeros(2))
        shaped_offset_samples = NamedTupleShape(a = ScalarShape{Real}(), b = ScalarShape{Real}()).(offset_samples)
        @test flatview(bat_marginalize(offset_samples, 2).result.v) == [20.0 40.0]
        @test bat_marginalize(shaped_offset_samples, :b).result.v.b == [20.0, 40.0]
    end

    @testset "from distribution" begin
        marg = MarginalDist(prior, :ϕ, bins = 40, nsamples = 10^4)
        @test marg isa MarginalDist
        @test marg.dist isa UvBinnedDist
        @test isapprox(mean(marg.dist), 1, atol = 0.05)
    end

    @testset "nested named tuples" begin
        nested_prior = distprod(
            x = (a = Uniform(0, 1), b = (c = Normal(1, 0.2), d = MvNormal(zeros(2), I(2)), k = 7.0)),
            e = Uniform(0, 1)
        )
        nested_samples = bat_sample(nested_prior, IIDSampling(nsamples = 10^3), context).result

        @test asindex(nested_samples, :(x.b.c)) == 2
        @test asindex(nested_samples, :(x.b.d[2])) == 4
        @test asindex(nested_samples, :x) == [1, 2, 3, 4]
        @test_throws ArgumentError asindex(nested_samples, :(x[2]))
        @test_throws ArgumentError asindex(nested_samples, :(x.b.k))
        @test_throws ArgumentError asindex(nested_samples, :(x.nope))
        @test_throws ArgumentError MarginalDist(nested_samples, :(x(e)))

        marg = MarginalDist(nested_samples, :(x.b.c), bins = 40)
        @test marg.dist isa UvBinnedDist
        @test isapprox(mean(marg.dist), 1, atol = 0.05)
        @test MarginalDist(nested_samples, 2, bins = 40).dist isa UvBinnedDist

        marg_2d = MarginalDist(nested_samples, (:(x.b.c), :e), bins = (20, 20))
        @test keys(varshape(marg_2d)) == (Symbol("x.b.c"), :e)
        @test keys(varshape(MarginalDist(nested_samples, :([x.b.c, e]), bins = (20, 20)))) == (Symbol("x.b.c"), :e)
        @test varshape(MarginalDist(nested_samples, :x, bins = 5)) == NamedTupleShape(x = varshape(nested_prior).x.shape)
    end

    @testset "bat_marginalize" begin
        weighted = DensitySampleVector(v = shaped_samples.v, logd = shaped_samples.logd, weight = rand(1:3, length(shaped_samples)))
        marg = bat_marginalize(weighted, :ϕ).result
        @test marg.v.ϕ == weighted.v.ϕ && marg.weight == weighted.weight && all(isnan, marg.logd)

        flat = BAT.flatbatch(unshaped_samples.v)
        for vsel in (1:2, [1:2], :(1:2), [1, 2], (1, 2))
            @test BAT.flatbatch(bat_marginalize(unshaped_samples, vsel).result.v) == flat[1:2, :]
        end
        @test propertynames(bat_marginalize(shaped_samples, 2:3).result.v) == (:θ⌞2⌟, :ϕ)
        mixed = bat_marginalize(shaped_samples, (:ϕ, 1)).result
        @test mixed.v.ϕ == shaped_samples.v.ϕ && mixed.v.θ⌞1⌟ == flat[1, :]
        @test_throws ArgumentError bat_marginalize(shaped_samples, 4)
        @test_throws ArgumentError bat_marginalize(unshaped_samples, :ϕ)

        const_prior = distprod(a = Normal(), c = 4.2)
        const_samples = bat_sample(const_prior, IIDSampling(nsamples = 10), context).result
        with_const = bat_marginalize(const_samples, (:c, :a)).result
        @test with_const.v.c isa Fill && with_const.v.a == const_samples.v.a
        @test_throws ArgumentError bat_marginalize(const_samples, :c)
    end

    @testset "marginals of marginals" begin
        data = (randn(10^4), randn(10^4) .+ 1, randn(10^4) .- 1)
        hist = fit(Histogram, data, ([-4.0, -1.0, 0.0, 0.5, 4.0], -3:0.5:5, -5:1:3))
        marg_3d = MarginalDist(MvBinnedDist(hist))
        bin_probs(d, edges) = [cdf(d, b) - cdf(d, a) for (a, b) in zip(edges[1:end-1], edges[2:end])]
        for i in 1:3
            m = MarginalDist(marg_3d, i)
            @test m.dist isa UvBinnedDist
            @test bin_probs(m.dist, hist.edges[i]) ≈ vec(sum(hist.weights, dims = Tuple(setdiff(1:3, i)))) / sum(hist.weights)
        end
        h_31 = convert(Histogram, MarginalDist(marg_3d, (3, 1)).dist)
        @test h_31.edges == (hist.edges[3], hist.edges[1])
        @test h_31.weights ≈ permutedims(convert(Histogram, MarginalDist(marg_3d, [1, 3]).dist).weights)

        marg_2d = MarginalDist(shaped_samples, (:ϕ, :(θ[2])), bins = 20)
        @test MarginalDist(marg_2d, :ϕ).dist isa UvBinnedDist
        @test keys(varshape(MarginalDist(marg_2d, 2))) == (:θ⌞2⌟,)
    end

    @testset "contour levels" begin
        # A single bin covers the probabilities 0.683 and 0.955:
        @test calculate_levels(Histogram((0:3,), [50, 49, 1]), [0.683, 0.955, 0.997]) ≈ [1, 49, 49, 110]
        hist = fit(Histogram, (randn(10^4), randn(10^4)), nbins = 20)
        levels = calculate_levels(hist, [0.997, 0.683, 0.955])
        @test issorted(levels) && length(levels) == 4
        for (p, l) in zip([0.997, 0.955, 0.683], levels)
            @test sum(filter(>=(l), hist.weights)) >= p * sum(hist.weights)
        end
    end

    @testset "bin centers and marginal modes" begin
        data1 = [1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 9, 10]
        hist_1d = fit(Histogram, data1, nbins = 10, closed = :left)
        marg_1d = MarginalDist(UvBinnedDist(hist_1d))

        @test get_bin_centers(marg_1d) == [collect(1.5:1:10.5)]
        @test find_marginalmodes(marg_1d) == [[5.5], [9.5]]

        data2 = [10, 20, 30, 40, 50, 50, 60, 70, 80, 90, 90, 100]
        hist_2d = fit(Histogram, (data1, data2), nbins = 10, closed = :left)
        marg_2d = MarginalDist(MvBinnedDist(hist_2d))

        @test get_bin_centers(marg_2d) == [collect(1.5:1:10.5), collect(15:10:105)]
        @test find_marginalmodes(marg_2d) == [[5.5, 55.0], [9.5, 95.0]]
    end
end
