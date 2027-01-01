# This file is a part of BAT.jl, licensed under the MIT License (MIT).

using BAT
using Test

using ArraysOfArrays, Distributions, IntervalSets, Logging, Random123
using DensityInterface: logfuncdensity
using HeterogeneousComputing: get_compute_unit
import GPUArraysCore, MeasureBase
using JLArrays

# Operations on device arrays must not fall back to scalar indexing:
GPUArraysCore.allowscalar(false)


mutable struct RetryInitFixture <: InitvalAlgorithm
    calls::Int
end

function BAT.bat_initval_impl(::BAT.MeasureLike, init::RetryInitFixture, ::BATContext)
    init.calls += 1
    return (result = [init.calls == 1 ? 10.5 : 0.5],)
end


@testset "MCMCRetryInit" begin
    initval = RetryInitFixture(0)
    algorithm = TransformedMCMC(
        proposal = RandomWalk(proposaldist = Normal(0, 1e-12)),
        pretransform = DoNotTransform(),
        adaptive_transform = BAT.NoAdaptiveTransform(),
        init = MCMCRetryInit(
            max_init_tries = 2,
            nsteps_init = 1,
            initval_alg = initval,
        ),
        burnin = MCMCMultiCycleBurnin(max_ncycles = 0, nsteps_final = 0),
        convergence = AssumeConvergence(),
        nchains = 1,
        nwalkers = 1,
        nsteps = 2,
        nonzero_weights = false,
        strict = false,
    )
    result = with_logger(NullLogger()) do
        bat_sample(
            Uniform(0, 1),
            algorithm,
            BATContext(rng = Philox4x((564, 83))),
        ).result
    end

    @test all(isfinite, result.logd)
    @test initval.calls == 2

    @testset "rerolls walkers on devices" begin
        # Only the first of the walkers starts outside of the support:
        initval = RetryInitFixture(0)
        target = PosteriorMeasure(logfuncdensity(x -> x[1] < 10 ? 0.0 : -Inf), MeasureBase.StdNormal()^1)
        algorithm = TransformedMCMC(
            proposal = RandomWalk(proposaldist = Normal(0, 1e-12)),
            pretransform = DoNotTransform(),
            init = MCMCRetryInit(max_init_tries = 2, nsteps_init = 1, initval_alg = initval),
            nchains = 1,
            nwalkers = 3,
        )
        context = BATContext(cunit = get_compute_unit(JLArray([0.0])))
        (; mcmc_states, outputs) = with_logger(NullLogger()) do
            BAT.mcmc_init!(algorithm, batmeasure(target), algorithm.init, BAT.nop_func, context)
        end

        @test initval.calls == 3 + 1
        samples = only(mcmc_states).chain_state.current.x
        @test samples.logd isa JLArray && all(isfinite, samples.logd)
        @test Array(flatview(samples.v)) ≈ fill(0.5, 1, 3)
        @test all(walker_samples -> all(v -> v ≈ [0.5], walker_samples.v), only(outputs))
    end

    @testset "default for several walkers" begin
        # Chain pools are for chains with a single walker, they pass their
        # settings on:
        algorithm = TransformedMCMC(nchains = 2, nwalkers = 8, nsteps = 1000)
        @test algorithm.init isa MCMCChainPoolInit
        smplres = with_logger(NullLogger()) do
            BAT.sample_and_verify(MvNormal([1.0, 2.0], [2.0 0.5; 0.5 1.0]), algorithm, MvNormal([1.0, 2.0], [2.0 0.5; 0.5 1.0]), BATContext(rng = Philox4x((564, 84))), max_retries = 0)
        end
        @test smplres.verified
        @test length(unique((id.chainid, id.walkerid) for id in smplres.result.info)) == 2 * 8

        pool_init = MCMCChainPoolInit(init_tries_per_chain = 2..5, nsteps_init = 70, initval_alg = initval, strict = false)
        @test BAT._retry_init(pool_init) == MCMCRetryInit(5, 70, initval, false)
    end
end
