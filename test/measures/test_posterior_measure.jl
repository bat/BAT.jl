# This file is a part of BAT.jl, licensed under the MIT License (MIT).

using BAT
using Test

using ArraysOfArrays, DensityInterface, Distributions, FunctionChains, ValueShapes
using Adapt: adapt
using HeterogeneousComputing: get_compute_unit
using JLArrays: JLArray
import GPUArraysCore
using PropertyFunctions: PropertyFunction, @pf
using MeasureBase: WeightedMeasure, weightedmeasure, logdensities, insupportof
import ForwardDiff, Zygote

# Operations on device arrays must not fall back to scalar indexing:
GPUArraysCore.allowscalar(false)

@testset "posterior_measure" begin
    prior = distprod(m_offs = Uniform(-2, 2), s = Uniform(0.1, 2))
    ℒ = logfuncdensity(p -> logpdf(Normal(p.mu, p.sigma), 1.2))
    reparam = q -> (mu = q.m_offs + 1.0, sigma = q.s)
    q = (m_offs = 0.0, s = 0.5)

    @testset "transformed likelihoods" begin
        # A function chain or composed function that ends in a density is a
        # transformed likelihood, the transform gets precomposed:
        for f_likelihood in (fchain(reparam, ℒ), ℒ ∘ reparam)
            ℒ_split, g = BAT._split_density_transform(f_likelihood)
            @test ℒ_split === ℒ
            @test g(q) == reparam(q)
            @test logdensityof(BAT.getlikelihood(PosteriorMeasure(f_likelihood, prior)), q) ≈ logdensityof(ℒ, reparam(q))
        end

        scale = q -> (m_offs = 2 * q.m_scaled, s = q.s)
        q_scaled = (m_scaled = 0.0, s = 0.5)
        ℒ_nested = BAT.getlikelihood(PosteriorMeasure(ℒ ∘ reparam ∘ scale, prior))
        @test logdensityof(ℒ_nested, q_scaled) ≈ logdensityof(ℒ, reparam(scale(q_scaled)))

        # Precomposition keeps the structure of the likelihood intact:
        jlike = joint_likelihood(ℒ, logfuncdensity(p -> logpdf(Exponential(p.sigma), 0.4)))
        ℒ_joint = BAT.getlikelihood(PosteriorMeasure(fchain(reparam, jlike), prior))
        @test ℒ_joint isa BAT.JointLikelihood
        @test logdensityof(ℒ_joint, q) ≈ logdensityof(jlike, reparam(q))

        # Functions that don't end in a density are evaluated via logvalof:
        f_dval = q -> jlike(reparam(q))
        @test BAT._split_density_transform(f_dval) === nothing
        @test logdensityof(BAT.getlikelihood(PosteriorMeasure(f_dval, prior)), q) ≈ logdensityof(jlike, reparam(q))
    end

    @testset "variate shapes" begin
        posterior = PosteriorMeasure(ℒ ∘ reparam, prior)
        shp = varshape(posterior)
        x = (m_offs = 0.3, s = 0.9)
        @test varshape(unshaped(posterior)) == ArrayShape{Real}(2)
        @test logdensityof(unshaped(posterior), unshaped(x, shp)) ≈ logdensityof(posterior, x)
        @test varshape(shp(unshaped(posterior))) == shp
        @test logdensityof(shp(unshaped(posterior)), x) ≈ logdensityof(posterior, x)
    end

    @testset "likelihoods absorbed into property functions" begin
        # PropertyFunctions' function-chain fusion absorbs a following
        # likelihood into a property function. BATPropertyFunctionsExt
        # inverts the wrappers, so that the likelihood is precomposed with
        # the transform re-wrapped as a property function:
        pf = @pf (mu = $m_offs + 1.0, sigma = $s)
        f_likelihood = ffchain(pf, ℒ)
        @test f_likelihood isa PropertyFunction

        ℒ_split, g = BAT._split_density_transform(f_likelihood)
        @test ℒ_split === ℒ
        @test g isa PropertyFunction{typeof(pf).parameters[1]}
        @test g(q) == pf(q)

        @test logdensityof(BAT.getlikelihood(PosteriorMeasure(f_likelihood, prior)), q) ≈ logdensityof(ℒ, pf(q))
    end

    @testset "reweighting" begin
        posterior = PosteriorMeasure(ℒ ∘ reparam, prior)
        logw = 1.7

        # `weightedmeasure` keeps MeasureBase's generic semantics:
        wm = weightedmeasure(logw, posterior)
        @test wm isa WeightedMeasure
        @test logdensityof(wm, q) ≈ logdensityof(posterior, q) + logw

        # BAT's own reweighting rescales the likelihood instead:
        bwm = BAT._bat_weightedmeasure(logw, posterior)
        @test bwm isa PosteriorMeasure
        @test BAT.getprior(bwm) === BAT.getprior(posterior)
        @test logdensityof(bwm, q) ≈ logdensityof(posterior, q) + logw
    end

    @testset "batched evaluation" begin
        mv_prior = batmeasure(product_distribution([Uniform(-2, 2), Uniform(0.1, 2)]))
        ℒ_v = logfuncdensity(p -> logpdf(Normal(p[1] + 1, p[2]), 1.2))
        # The last variate lies outside of the prior's support:
        X = nestedview([0.0 1.0 -3.0; 0.5 1.5 0.5])

        posterior = PosteriorMeasure(ℒ_v, mv_prior)
        logd_ref = [logdensityof(mv_prior, x) + logdensityof(ℒ_v, x) for x in X]
        @test logdensities(posterior, X) ≈ [logd_ref[1:2]; -Inf]

        # The likelihood must not be evaluated where the prior vanishes:
        ℒ_strict = logfuncdensity(p -> insupportof(mv_prior, p) ? logdensityof(ℒ_v, p) : error("outside of the prior's support"))
        @test logdensities(PosteriorMeasure(ℒ_strict, mv_prior), X) ≈ [logd_ref[1:2]; -Inf]
    end

    @testset "density value types" begin
        # A prior and a likelihood of different precision give values of one
        # type, also outside of the support of the prior:
        posterior = PosteriorMeasure(logfuncdensity(_ -> -0.5), Uniform(0f0, 1f0))
        @test logdensityof(posterior, 0.5f0) isa Float64
        @test logdensityof(posterior, 2f0) === -Inf
        @test logdensities(posterior, Float32[0.5, 2]) isa Vector{Float64}
        @test logdensities(posterior, Float32[2, 3]) isa Vector{Float64}
    end

    @testset "evaluation on a compute unit" begin
        cunit = get_compute_unit(JLArray(Float64[0]))
        obs = [0.9, 1.2, 1.4]
        posterior = PosteriorMeasure(logfuncdensity(q -> sum(logpdf.(Normal(q.m_offs + 1.0, q.s), obs))), prior)
        # The data that the likelihood function captures moves along:
        @test logdensityof(BAT.getlikelihood(adapt(cunit, posterior))).obs isa JLArray

        m, _ = BAT.transform_and_unshape(NormalBased(), posterior, BATContext())
        Z = randn(2, 8)
        logd = BAT.checked_logdensities(adapt(cunit, m), nestedview(JLArray(Z)))
        @test logd isa JLArray
        @test Array(logd) ≈ BAT.checked_logdensities(m, nestedview(Z))

        # The batch is transported as a whole there, also to variates with
        # array-valued components. The likelihood is not evaluated where the
        # prior density is zero:
        prior_c = distprod(a = Normal(), c = Normal.([1.0, -1.0], 0.5))
        likelihood_c = logfuncdensity(v -> isfinite(v.a) ? -abs2(v.a - v.c[1]) - abs2(v.c[2]) : error("non-finite variate"))
        posterior_c = PosteriorMeasure(likelihood_c, prior_c)
        m_c, _ = BAT.transform_and_unshape(NormalBased(), posterior_c, BATContext())
        Z_c = randn(3, 8)
        Z_c[1, 2] = Inf
        logd_c = BAT.checked_logdensities(adapt(cunit, m_c), nestedview(JLArray(Z_c)))
        @test logd_c isa JLArray && Array(logd_c)[2] == -Inf
        @test Array(logd_c) ≈ BAT.checked_logdensities(m_c, nestedview(Z_c))

        # The evaluation at the variates of a batch can be adapted repeatedly:
        at_variate = BAT._PosteriorLogvalAt(likelihood_c, rand(prior_c^3))
        @test adapt(Array, adapt(Array, at_variate))(0.5, 2) == at_variate(0.5, 2)
    end

    @testset "AD through measure construction" begin
        # Regression test: constructing the measure inside the differentiated
        # function must not break Zygote (its pullback for splatted function
        # composition, as used by ffcomp, is defective):
        x = [0.3, 0.6]
        f_logd = x -> logdensityof(unshaped(PosteriorMeasure(ℒ ∘ reparam, prior)), x)
        @test Zygote.gradient(f_logd, x)[1] ≈ ForwardDiff.gradient(f_logd, x)
    end
end
