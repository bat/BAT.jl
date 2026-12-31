# This file is a part of BAT.jl, licensed under the MIT License (MIT).

using BAT
using Test

using Distributed, LinearAlgebra, Logging, Random
using ArraysOfArrays, Distributions, PDMats, StatsBase, StructArrays, ValueShapes
using FillArrays: Fill
using DensityInterface
using HeterogeneousComputing: get_compute_unit, rootrng
using Random123
using JLArrays
import GPUArraysCore

# Operations on device arrays must not fall back to scalar indexing:
GPUArraysCore.allowscalar(false)


@testset "mcmc_sample" begin
    mvec = [-0.3, 0.3]
    cmat = [1.0 1.5; 1.5 4.0]
    Σ = @inferred PDMat(cmat)
    mv_dist = MvNormal(mvec, Σ)
    likelihood = logfuncdensity(logdensityof(batmeasure(mv_dist)))
    prior = product_distribution(Uniform.([-5, -8], [5, 8]))
    nchains = 4
    nwalkers = 1
    nsteps = 10^4

    samplingalg_MW = @inferred(TransformedMCMC(pretransform = DoNotTransform(), nchains = nchains, nwalkers = nwalkers, nsteps = nsteps))

    smplres = BAT.sample_and_verify(
        PosteriorMeasure(likelihood, prior), samplingalg_MW, mv_dist,
        BATContext(rng = Philox4x((564, 41))), max_retries = 0,
    )
    samples = smplres.result
    @test smplres.verified
    @test (nchains * nsteps - sum(samples.weight)) < 100

    samplingalg_PW = @inferred TransformedMCMC(proposal = RandomWalk(), pretransform = DoNotTransform(), nwalkers = nwalkers, nsteps = 10^5, sample_weighting = ARPWeighting())

    smplres_pw = BAT.sample_and_verify(
        mv_dist, samplingalg_PW, mv_dist,
        BATContext(rng = Philox4x((564, 42))), max_retries = 0,
    )
    @test smplres_pw.verified

    gensamples(context::BATContext) = bat_sample(
        PosteriorMeasure(logfuncdensity(logdensityof(mv_dist)), prior),
        samplingalg_PW, context,
    ).result

    context = BATContext(rng = Philox4x((564, 43)))
    @test gensamples(context) != gensamples(context)
    @test gensamples(deepcopy(context)) == gensamples(deepcopy(context))

    @test_throws ArgumentError bat_sample(
        Normal(),
        TransformedMCMC(
            nchains = 1,
            init = MCMCChainPoolInit(nsteps_init = 1),
            burnin = MCMCMultiCycleBurnin(max_ncycles = 0),
        ),
    )

    smplres_normal = BAT.sample_and_verify(
        Normal(),
        TransformedMCMC(pretransform = DoNotTransform(), nwalkers = nwalkers, nsteps = 10^4),
        Normal(), BATContext(rng = Philox4x((564, 44))), max_retries = 0,
    )
    @test smplres_normal.verified

    @testset "structured samples" begin
        prior = distprod(a = Normal(), b = [Normal(), Normal()], c = 4.2, d = (x = Exponential(),))
        posterior = PosteriorMeasure(logfuncdensity(v -> -abs2(v.a - 0.5) / 2), prior)
        for pretransform in (NormalBased(), DoNotTransform())
            em = evalmeasure(
                posterior, TransformedMCMC(pretransform = pretransform, nsteps = 10^3, strict = false),
                BATContext(rng = Philox4x((564, 46))),
            )
            smpls = samplesof(em)
            @test smpls.v.c isa Fill && smpls.v.b isa ArrayOfSimilarArrays && smpls.v.d isa StructVector
            @test varshape(smpls) == varshape(prior)
            @test smpls.logd[1:5] ≈ [logdensityof(posterior, smpls.v[i]) for i in 1:5]
            rpt = sprint(show, MIME"text/plain"(), em)
            @test all(name -> occursin(name, rpt), ("b[2]", "d.x", "Fixed parameters", "MCMC chains"))
        end
    end

    @testset "sampling on devices" begin
        device_context(seed; kwargs...) = BATContext(; rng = rootrng(seed), cunit = get_compute_unit(JLArray([0.0])), kwargs...)
        algorithm(; kwargs...) = TransformedMCMC(;
            nchains = 2, nsteps = 100, burnin = MCMCMultiCycleBurnin(nsteps_per_cycle = 200, nsteps_final = 20), kwargs...
        )

        # Half of the effective sample size, which is overestimated for short
        # chains, see also `BAT.test_dist_samples`:
        moment_tolerance(em) = 5 / sqrt(BAT.getess(em) / 2)

        n = 8
        A = randn(Xoshiro(5), n, n)
        target = MvNormal(1.0:n, Symmetric(A * A' ./ n + I ./ 4))
        em = evalmeasure(target, algorithm(nwalkers = 256), device_context(1))
        samples, σ = samplesof(em), std(target)
        @test flatview(samples.v) isa AbstractMatrix{Float64} && !(flatview(samples.v) isa JLArray)
        @test sum(samples.weight) == 2 * 256 * 100
        @test BAT.getess(em) > 1000
        @test mean(samples) ./ σ ≈ mean(target) ./ σ norm = v -> maximum(abs, v) atol = moment_tolerance(em)
        @test cov(samples) ./ (σ * σ') ≈ cor(target) norm = v -> maximum(abs, v) atol = sqrt(2) * moment_tolerance(em)

        # The seed determines the samples:
        short_run(seed) = samplesof(evalmeasure(target, algorithm(nwalkers = 8, nsteps = 10), device_context(seed)))
        @test short_run(5) == short_run(5) != short_run(6)

        # The samples of one run can provide the initial values of another:
        em2 = evalmeasure(em, algorithm(nwalkers = 32, nsteps = 10), device_context(2))
        @test sum(samplesof(em2).weight) == 2 * 32 * 10

        # Posteriors, in single precision:
        prior = distprod(a = Normal(0.0f0, 1.0f0), b = Exponential(1.0f0), c = Normal.([1.0f0, -1.0f0], 0.5f0))
        posterior = PosteriorMeasure(logfuncdensity(v -> -abs2(v.a - 1) / 2), prior)
        em = evalmeasure(posterior, algorithm(nwalkers = 64), device_context(3, precision = Float32))
        samples = samplesof(em)
        @test varshape(samples) == varshape(prior)
        @test eltype(samples.logd) == Float32 && eltype(samples.v.a) == Float32
        @test samples.logd[1:5] ≈ [logdensityof(posterior, samples.v[i]) for i in 1:5]
        for (x, dist) in ((samples.v.a, Normal(0.5, sqrt(0.5))), (samples.v.b, Exponential()))
            weights = FrequencyWeights(samples.weight)
            @test mean(x, weights) ≈ mean(dist) atol = std(dist) * moment_tolerance(em)
        end

        # Single walkers with the default initialization:
        single_walker = algorithm(nwalkers = 1, strict = false, burnin = MCMCMultiCycleBurnin(max_ncycles = 0))
        samples = with_logger(NullLogger()) do
            bat_sample(target, single_walker, device_context(4)).result
        end
        @test sum(samples.weight) == 2 * 100
    end

    @testset "convergence tests" begin
        rng = Philox4x((564, 45))
        chains = [DensitySampleVector(v = nestedview(randn(rng, 2, 100)), logd = zeros(100)) for _ in 1:3]
        for alg in (GelmanRubinConvergence(), BrooksGelmanConvergence())
            vt = bat_convergence(chains, alg, BATContext()).result
            @test vt isa ValueAndThreshold{:max_Rsqr}
            @test convert(Bool, vt) == (vt.value <= vt.threshold)
        end
    end
end
