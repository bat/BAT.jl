# This file is a part of BAT.jl, licensed under the MIT License (MIT).

using BAT
using Test

using DensityInterface, Distributions, DistributionsAD, ValueShapes
using ForwardDiff, Zygote
using InverseFunctions
using StableRNGs: StableRNG

@testset "TuringDirichlet transforms" begin
    rng = StableRNG(0x44697269)
    context = BATContext(rng = StableRNG(0x44697270))

    alpha = [3.0, 4.0, 5.0, 6.0, 7.0]
    dirich = DistributionsAD.TuringDirichlet(alpha)

    stdmvuni = BAT.StandardMvUniform(length(alpha) - 1)
    @test BAT.eff_totalndof(dirich) == length(alpha) - 1
    @test BAT.std_dist_to(dirich) == stdmvuni
    @test BAT.std_dist_from(dirich) == stdmvuni

    src_v = rand(rng, stdmvuni)
    trg_v = BAT.apply_dist_trafo(dirich, stdmvuni, src_v)
    @test sum(trg_v) ≈ 1
    @test all(>=(0), trg_v)
    @test BAT.apply_dist_trafo(stdmvuni, dirich, trg_v) ≈ src_v rtol = 1e-5

    f = inverse(BAT.DistributionTransform(Uniform, dirich))
    @test f(src_v) ≈ trg_v
    @test f(src_v) ≈ inverse(BAT.DistributionTransform(Uniform, Dirichlet(alpha)))(src_v)
    @test ForwardDiff.jacobian(f, src_v) ≈ Zygote.jacobian(f, src_v)[1] rtol = 1e-4

    # Under Zygote, DistributionsAD turns the Dirichlet constructor into TuringDirichlet:
    g = v -> inverse(BAT.DistributionTransform(Uniform, Dirichlet(alpha)))(v)
    @test ForwardDiff.jacobian(g, src_v) ≈ Zygote.jacobian(g, src_v)[1] rtol = 1e-4

    prior = NamedTupleDist(a = Normal(), b = dirich)
    posterior = PosteriorMeasure(logfuncdensity(v -> logpdf(Normal(), v.a)), prior)
    transformed = bat_transform(UniformBased(), posterior, context).result
    @test transformed.prior.dist == BAT.StandardMvUniform(length(alpha))
    @test isfinite(logdensityof(transformed, rand(rng, transformed.prior.dist)))
end
