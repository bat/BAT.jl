# This file is a part of BAT.jl, licensed under the MIT License (MIT).

using BAT
using Test

using CUDA, MLDataDevices
using DensityInterface, Distributions, LinearAlgebra, Logging, Random, StatsBase
using HeterogeneousComputing: DeviceUnit
using ValueShapes: varshape

if CUDA.functional()
    # Operations on device arrays must not fall back to scalar indexing:
    CUDA.allowscalar(false)

    cunit = DeviceUnit(MLDataDevices.with_eltype(MLDataDevices.CUDADevice(), nothing))
    cuda_context(seed; precision = Float32) = BATContext(; precision, cunit, rng = Xoshiro(seed))
    algorithm(; kwargs...) = TransformedMCMC(;
        proposal = RandomWalk(), nchains = 2, nsteps = 100,
        burnin = MCMCMultiCycleBurnin(nsteps_per_cycle = 200, nsteps_final = 20), kwargs...
    )
    run_mcmc(target, alg, context) = with_logger(() -> evalmeasure(target, alg, context), NullLogger())

    # Half of the effective sample size, which is overestimated for short
    # chains:
    moment_tolerance(em) = 5 / sqrt(BAT.getess(em) / 2)

    @testset "MCMC sampling of a measure" begin
        n = 8
        A = randn(Xoshiro(5), n, n)
        target = MvNormal(1.0:n, Symmetric(A * A' ./ n + I ./ 4))
        σ = std(target)
        for (precision, proposaldist) in ((Float32, TDist(1.0)), (Float64, Normal()))
            em = run_mcmc(target, algorithm(nwalkers = 256, proposal = RandomWalk(; proposaldist)), cuda_context(1; precision))
            samples = samplesof(em)
            @test sum(samples.weight) == 2 * 256 * 100
            @test mean(samples) ./ σ ≈ mean(target) ./ σ norm = v -> maximum(abs, v) atol = moment_tolerance(em)
            @test cov(samples) ./ (σ * σ') ≈ cor(target) norm = v -> maximum(abs, v) atol = sqrt(2) * moment_tolerance(em)
        end
    end

    @testset "MCMC sampling of a posterior" begin
        # The likelihood runs in a GPU kernel, with the data that it captures
        # on the device and a variate with an array-valued component:
        data = randn(Xoshiro(3), Float32, 1000) .* 0.5f0 .+ 1.5f0
        likelihood = let data = data
            logfuncdensity(function (v)
                logd = -abs2(v.shift[1] - v.shift[2])
                for x in data
                    logd -= abs2((x - v.mu) / v.sigma) / 2 + log(v.sigma)
                end
                return ifelse(v.sigma > 0, logd, oftype(logd, -Inf))
            end)
        end
        prior = distprod(mu = Normal(0.0f0, 3.0f0), sigma = Exponential(1.0f0), shift = Normal.([1.0f0, -1.0f0], 0.5f0))
        posterior = PosteriorMeasure(likelihood, prior)

        em = run_mcmc(posterior, algorithm(nwalkers = 64), cuda_context(2))
        samples = samplesof(em)
        @test varshape(samples) == varshape(prior)
        @test eltype(samples.logd) == Float32 && eltype(samples.v.mu) == Float32
        @test samples.logd[1:5] ≈ [logdensityof(posterior, samples.v[i]) for i in 1:5] rtol = 1e-4
        weights = FrequencyWeights(samples.weight)
        @test mean(samples.v.mu, weights) ≈ mean(data) atol = 3 * std(data) / sqrt(length(data))
        @test mean(samples.v.sigma, weights) ≈ std(data) rtol = 0.1
    end

    @testset "invalid density values" begin
        # The same exception as on the host, with the variate on the host:
        invalid = PosteriorMeasure(logfuncdensity(v -> ifelse(v.a > 1, NaN32, -abs2(v.a))), distprod(a = Normal(0.0f0, 1.0f0)))
        err = try
            run_mcmc(invalid, algorithm(nwalkers = 64, strict = false), cuda_context(3))
        catch e
            e
        end
        while err isa Union{TaskFailedException,CompositeException}
            err = err isa TaskFailedException ? err.task.exception : first(err.exceptions)
        end
        @test err isa BAT.EvalException && isnan(err.ret) && !(err.v isa CuArray)
    end
else
    @warn "No functional CUDA GPU, skipping the tests of BAT with CUDA"
end
