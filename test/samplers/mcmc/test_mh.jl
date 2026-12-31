# This file is a part of BAT.jl, licensed under the MIT License (MIT).
using BAT
using Test

using LinearAlgebra
using StatsBase, Distributions, ValueShapes, ArraysOfArrays, DensityInterface, StructArrays
using MeasureBase
using Random123
using AffineMaps: MulAdd
using HypothesisTests: ApproximateOneSampleKSTest, pvalue

@testset "RandomWalk" begin
    context = BATContext(rng = Philox4x((564, 38)))
    objective = distprod(a = Normal(1, 1.5), b = MvNormal([-1.0, 2.0], [2.0 1.5; 1.5 3.0]))

    shaped_target = @inferred(batmeasure(objective))
    @test shaped_target isa MeasureBase.AbstractProductMeasure
    target = unshaped(shaped_target)
    @test target isa MeasureBase.PushforwardMeasure

    proposal = RandomWalk()
    nchains = 4
    nwalkers = 1

    samplingalg = TransformedMCMC(nchains = nchains, nwalkers = nwalkers)

    @testset "MCMC iteration" begin
        context = BATContext(rng = Philox4x((564, 50)))
        nsteps = 10^5
        nsteps_adapt = div(nsteps, 10)

        v_inits = BAT.bat_ensemble_initvals(target, InitFromTarget(), nwalkers, context)
        # TODO: MD, Reactivate type inference tests
        # chain = @inferred(BAT.MCMCChainState(samplingalg, target, 1, unshaped.(v_inits), deepcopy(context)))
        mcmc_state = BAT.MCMCState(samplingalg, target, 1, unshaped.(v_inits), deepcopy(context))

        # Adaptation phase, discard samples:
        mcmc_state = BAT.mcmc_iterate!!(nothing, mcmc_state; max_nsteps = nsteps_adapt, nonzero_weights = false)

        chain_output = BAT._empty_chain_outputs(mcmc_state)
        mcmc_state = BAT.mcmc_iterate!!(chain_output, mcmc_state; max_nsteps = nsteps, nonzero_weights = false)

        samples = BAT._empty_DensitySampleVector(mcmc_state)
        for walker_output in chain_output
            append!(samples, walker_output)
        end

        @test mcmc_state.chain_state.stepno == nsteps + nsteps_adapt
        @test minimum(samples.weight) == 0
        @test isapprox(length(samples), nsteps, atol = 20)
        @test sum(samples.weight) == nsteps
        @test isapprox(mean(samples), [1, -1, 2], atol = 0.2)
        @test isapprox(cov(samples), cat(1.5^2, [2.0 1.5; 1.5 3.0]; dims = (1, 2)), atol = 0.3)

        chain_output = BAT._empty_chain_outputs(mcmc_state)
        mcmc_state = BAT.mcmc_iterate!!(chain_output, mcmc_state; max_nsteps = 10^3, nonzero_weights = true)

        samples = BAT._empty_DensitySampleVector(mcmc_state)
        for walker_output in chain_output
            append!(samples, walker_output)
        end

        @test minimum(samples.weight) == 1
    end

    @testset "MCMC tuning and burn-in" begin
        context = BATContext(rng = Philox4x((564, 51)))
        init_alg = MCMCChainPoolInit()
        tuning_alg = AdaptiveAffineTuning()
        burnin_alg = MCMCMultiCycleBurnin()
        convergence_test = BrooksGelmanConvergence()
        strict = true
        nonzero_weights = false
        callback = (x...) -> nothing
        max_nsteps = 10^5

        samplingalg = TransformedMCMC(
            proposal = proposal,
            transform_tuning = tuning_alg,
            burnin = burnin_alg,
            nchains = nchains,
            nwalkers = nwalkers,
            convergence = convergence_test,
            strict = strict,
            nonzero_weights = nonzero_weights
        )

        init_result = @inferred(BAT.mcmc_init!(samplingalg, target, init_alg, callback, context))

        (mcmc_states, chain_outputs) = init_result

        # TODO: MD, Reactivate, for some reason fail
        # @test tuners isa AbstractVector{<:BAT.AdaptiveAffineTuningState}
        @test chain_outputs isa AbstractVector{<:AbstractVector{<:DensitySampleVector}}

        mcmc_states = BAT.mcmc_burnin!(chain_outputs, mcmc_states, samplingalg, callback)

        BAT.next_cycle!.(mcmc_states)

        mcmc_states = BAT.mcmc_iterate!!(
            chain_outputs,
            mcmc_states;
            max_nsteps = div(max_nsteps, length(mcmc_states)),
            nonzero_weights = nonzero_weights
        )

        samples = BAT._merge_chain_outputs(first(mcmc_states), chain_outputs)

        # The initial sample in each cycle has weight 0, but is still saved to output. Depending on whether or not
        # the final proposed sample is accepted, the length of the final output may vary
        @test isapprox(length(samples), sum(samples.weight), atol = nchains * mcmc_states[1].chain_state.info.cycle)
        @test BAT.test_dist_samples(unshaped(objective), samples)
    end

    @testset "bat_sample" begin
        samples = bat_sample(
            shaped_target,
            TransformedMCMC(
                proposal = proposal,
                pretransform = DoNotTransform(),
                store_burnin = true
            ),
            BATContext(rng = Philox4x((564, 52)))
        ).result

        @test first(samples).info.chaincycle == 1

        smplres = BAT.sample_and_verify(
            shaped_target,
            TransformedMCMC(
                proposal = proposal,
                pretransform = DoNotTransform()
            ),
            objective,
            BATContext(rng = Philox4x((564, 39))),
            max_retries = 0,
        )
        samples = smplres.result
        @test first(samples).info.chaincycle >= 2
        @test samples.v isa StructVector && varshape(samples) == varshape(objective)
        @test smplres.verified
    end

    @testset "innovations" begin
        n, k, scale = 3, 10^5, 0.7
        genctx = BAT.get_gencontext(BATContext(rng = Philox4x((564, 60))))
        draw(innovations) = BAT._draw_innovations(BAT._BatchedWalkerDraws(genctx, collect(1:k)), innovations, n)
        ks_pvalue(x, d) = pvalue(ApproximateOneSampleKSTest(x, d))

        # Normal innovations in each dimension, independent of each other:
        E = draw(BAT._NormalInnovations(scale))
        @test size(E) == (n, k)
        @test ks_pvalue(E[2, :], Normal(0, scale)) > 1e-3
        @test ks_pvalue(vec(sum(abs2, E; dims = 1)) ./ scale^2, Chisq(n)) > 1e-3

        # Innovations with a multivariate t-distribution, also for degrees of
        # freedom that are not integers:
        for ν in (1.0, 3.0, 2.5)
            E = draw(BAT._TInnovations(ν, scale))
            @test ks_pvalue(E[2, :] ./ scale, TDist(ν)) > 1e-3
            @test ks_pvalue(vec(sum(abs2, E; dims = 1)) ./ (n * scale^2), FDist(n, ν)) > 1e-3
        end

        # Zero-centered normal and t innovations are symmetric, so the random
        # walk has no Hastings terms for them:
        for proposaldist in (Normal(0, 2), TDist(1.0), batmeasure(TDist(3.0)))
            innovations = BAT._full_random_walk_proposal(proposaldist, n)
            @test innovations isa BAT._SymmetricInnovations
            _, hastings = BAT._random_walk_transition(BAT._BatchedWalkerDraws(genctx, collect(1:4)), innovations, n)
            @test iszero(hastings)
        end

        # Other innovation measures may be asymmetric and keep them:
        innovations = pushfwd(MulAdd(Diagonal(fill(0.8, 3)), [0.5, -0.3, 0.2]), StdNormal()^3)
        @test BAT.sample_and_verify(
            target,
            TransformedMCMC(proposal = RandomWalk(proposaldist = innovations), pretransform = DoNotTransform()),
            unshaped(objective),
            BATContext(rng = Philox4x((564, 61))),
            max_retries = 0,
        ).verified
    end

    @testset "MCMC sampling in transformed space" begin
        prior = BAT.example_posterior().prior
        ref_dist = BAT.example_prior()
        likelihood = logfuncdensity(v -> 0)
        inner_posterior = PosteriorMeasure(likelihood, prior)
        # Test with nested posteriors:
        posterior = PosteriorMeasure(likelihood, inner_posterior)
        smplres = BAT.sample_and_verify(
            posterior,
            TransformedMCMC(proposal = RandomWalk(), pretransform = NormalBased()),
            ref_dist,
            BATContext(rng = Philox4x((564, 40))),
            max_retries = 0,
        )
        @test smplres.verified
    end
end
