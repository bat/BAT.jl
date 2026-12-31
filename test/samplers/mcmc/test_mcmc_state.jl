# This file is a part of BAT.jl, licensed under the MIT License (MIT).

using BAT
using Test

using Accessors, ArraysOfArrays, Distributions, LinearAlgebra, Random
using DensityInterface: logdensityof, logfuncdensity
using JLArrays
import GPUArraysCore
using AffineMaps: MulAdd
using StaticArrays: SMatrix
using HeterogeneousComputing: CPUnit, get_compute_unit, get_gencontext, rootrng
import MeasureBase

# Operations on device arrays must not fall back to scalar indexing:
GPUArraysCore.allowscalar(false)

const device_cunit = get_compute_unit(JLArray(Float32[0]))

# The states of a chain on the host and of the same chain on a device, which
# get the same random draws:
function host_and_device_states(target, x_init; block_nsteps = nothing, kwargs...)
    algorithm = TransformedMCMC(; pretransform = DoNotTransform(), nwalkers = length(x_init), kwargs...)
    host = BAT.MCMCState(algorithm, target, 1, x_init, BATContext(rng = rootrng(5648)))
    device = BAT.MCMCState(algorithm, target, 1, x_init, BATContext(rng = rootrng(5648), cunit = device_cunit))
    @reset device.chain_state.step_rngs = host.chain_state.step_rngs
    if !isnothing(block_nsteps)
        @reset device.chain_state.output = BAT._device_output_block(device.chain_state.current.x, block_nsteps)
    end
    foreach(BAT.next_cycle!, (host, device))
    return host, device
end

approx_same(a::DensitySampleVector, b::DensitySampleVector) =
    Array(flatview(a.v)) ≈ Array(flatview(b.v)) && Array(a.logd) ≈ Array(b.logd) &&
    Array(a.weight) == Array(b.weight) && a.info == b.info && a.aux == b.aux

@testset "mcmc_state" begin
    @testset "sample selection" begin
        n, k = 3, 6
        function samples(seed)
            rng = Xoshiro(seed)
            DensitySampleVector(
                v = nestedview(randn(rng, n, k)), logd = randn(rng, k), weight = rand(rng, 1:5, k),
                info = [BAT.MCMCSampleID(1, i, seed, 0, 1, true) for i in 1:k], aux = fill(nothing, k),
            )
        end
        a, b = samples(1), samples(2)
        mask = [true, false, false, true, true, false]
        selected = deepcopy(b)
        selected[findall(mask)] = a[findall(mask)]

        @test BAT._select_samples!(samples(3), mask, a, b) == selected
        # The destination may be one of the sources:
        @test BAT._select_samples!(deepcopy(a), mask, a, b) == selected
        a2, b2 = deepcopy(a), deepcopy(b)
        @test BAT._select_samples!(a2, mask, a2, b) == selected
        @test BAT._select_samples!(b2, mask, a, b2) == selected

        # Batches of variates on a device are selected as a whole:
        on_device(samples) = nestedview(JLArray(flatview(samples.v)))
        V = BAT._select_variates!(on_device(samples(3)), JLArray(mask), on_device(a), on_device(b))
        @test flatview(V) isa JLArray
        @test Array(flatview(V)) == flatview(selected.v)
    end

    @testset "walker draws on devices" begin
        # The random draws of a step are arrays on the compute unit of the
        # context, in its precision:
        genctx = get_gencontext(BATContext(precision = Float32, cunit = device_cunit))
        n, k = 3, 8
        draws = BAT._BatchedWalkerDraws(genctx, collect(1:k))
        for innovations in (BAT._NormalInnovations(0.5), BAT._TInnovations(1.0, 0.5), BAT._TInnovations(3.0, 0.5))
            E = BAT._draw_innovations(draws, innovations, n)
            @test E isa JLArray{Float32,2} && size(E) == (n, k)
        end
        @test BAT._walker_uniforms(draws) isa JLArray{Float32,1}
    end

    @testset "chain states on devices" begin
        n, k = 3, 4
        target = batmeasure(MvNormal(Float32[0.5, -0.5, 1.0], Float32[2.0 0.6 0.0; 0.6 1.0 0.3; 0.0 0.3 1.5]))
        x_init = nestedview(view(randn(Xoshiro(1), Float32, n, 2 * k), :, 1:k))
        context = BATContext(precision = Float32, cunit = device_cunit)
        algorithm(; kwargs...) = TransformedMCMC(; pretransform = DoNotTransform(), nwalkers = k, kwargs...)

        # Walker positions, transform and density values live on the compute
        # unit of the context and have its precision, given a target with
        # that precision. Also if the initial positions are not a plain array:
        chain = BAT.MCMCState(algorithm(), target, 1, x_init, context).chain_state
        for samples in (chain.current.x, chain.current.z, chain.proposed.x, chain.proposed.z)
            @test flatview(samples.v) isa JLArray{Float32,2}
            @test samples.logd isa JLArray{Float32,1} && samples.weight isa JLArray
        end
        @test chain.accepted isa JLArray{Bool,1}
        @test chain.f_transform.A isa LowerTriangular{Float32,<:JLArray}
        @test Array(flatview(chain.current.x.v)) ≈ flatview(x_init)
        @test Array(chain.current.x.logd) ≈ logdensityof(target).(x_init) rtol = 1e-5

        # Other MCMC components are refused, not run on the host instead:
        unsupported = (
            (proposal = HamiltonianMC(),),
            (proposal = MALAProposal(),),
            (proposal = RandomWalk(proposaldist = MeasureBase.StdNormal()^n),),
            (sample_weighting = ARPWeighting(),),
            (adaptive_transform = BAT.DiagonalAffineTransform(), transform_tuning = BAT.NoMCMCTransformTuning()),
        )
        for components in unsupported
            @test_throws "compute units other than the host" BAT.MCMCState(algorithm(; components...), target, 1, x_init, context)
        end
    end

    @testset "steps and output on devices" begin
        target = batmeasure(MvNormal([0.5, -0.5, 1.0], [2.0 0.6 0.0; 0.6 1.0 0.3; 0.0 0.3 1.5]))
        x_init = nestedview(randn(Xoshiro(1), 3, 5))
        no_tuning = (transform_tuning = BAT.NoMCMCTransformTuning(),)
        iterate_chain(output, state, nsteps; kwargs...) = BAT.mcmc_iterate!!(output, state; max_nsteps = nsteps, kwargs...)

        # The output that a device chain copies to the host in blocks is the
        # output of a host chain:
        for (block_nsteps, nonzero_weights, components) in (
            (nothing, true, (; no_tuning..., proposal = RandomWalk(proposaldist = Normal()))),
            (nothing, false, (; no_tuning..., adaptive_transform = BAT.NoAdaptiveTransform())),
            (1, true, no_tuning), (1, false, no_tuning), (7, true, no_tuning), (7, false, no_tuning)
        )
            states = host_and_device_states(target, x_init; block_nsteps, components...)
            outputs = map(BAT._empty_chain_outputs, states)
            @test typeof(outputs[1]) == typeof(outputs[2])

            # Steps that end within a block and at its end:
            for nsteps in (3, 7, 40)
                states = map((output, state) -> iterate_chain(output, state, nsteps; nonzero_weights), outputs, states)
                @test all(map(approx_same, outputs...))
            end

            # An iteration that gets cancelled after some steps, and steps
            # whose output isn't stored:
            foreach(BAT.next_cycle!, states)
            for _ in 1:3
                states = map(BAT.mcmc_step!!, states)
                foreach((output, state) -> BAT.get_samples!(output, state, nonzero_weights), outputs, states)
            end
            _cancelled = Threads.Atomic{Bool}(true)
            states = map((output, state) -> iterate_chain(output, state, 5; nonzero_weights, _cancelled), outputs, states)
            states = map(state -> iterate_chain(nothing, state, 10; nonzero_weights), states)
            states = map((output, state) -> iterate_chain(output, state, 5; nonzero_weights), outputs, states)
            @test all(map(approx_same, outputs...))

            chains = map(state -> state.chain_state, states)
            @test BAT.nsamples(chains[1]) == BAT.nsamples(chains[2])
            @test chains[1].nattempts == chains[2].nattempts && chains[1].stepno == chains[2].stepno
            for samplesof_chain in (BAT.current_sample, BAT.proposed_sample, BAT.current_sample_z, BAT.proposed_sample_z)
                @test approx_same(map(samplesof_chain, chains)...)
            end
        end

        # The transform of a one-dimensional chain has a diagonal factor:
        host, device = host_and_device_states(MeasureBase.StdNormal()^1, nestedview(randn(Xoshiro(1), 1, 5)); no_tuning...)
        @test approx_same(BAT.current_sample_z(host.chain_state), BAT.current_sample_z(device.chain_state))

        # Transforms that don't depend on the compute unit, like static ones,
        # belong to chains on the host:
        static_transform = BAT.CustomTransform(MulAdd(LowerTriangular(SMatrix{2,2}(2.0, 0.5, 0.0, 1.5)), zeros(2)))
        static_algorithm = TransformedMCMC(
            pretransform = DoNotTransform(), adaptive_transform = static_transform, nwalkers = 3; no_tuning...
        )
        chain = BAT.MCMCState(static_algorithm, MeasureBase.StdNormal()^2, 1, nestedview(randn(Xoshiro(1), 2, 3)), BATContext()).chain_state
        @test chain.current.z.logd ≈ chain.current.x.logd .+ log(3.0)

        # Iterations that run out of time don't flush the current samples:
        host, device = host_and_device_states(target, x_init; no_tuning...)
        host_output, device_output = BAT._empty_chain_outputs(host), BAT._empty_chain_outputs(device)
        for _ in 1:5
            host, device = BAT.mcmc_step!!(host), BAT.mcmc_step!!(device)
            BAT.get_samples!(host_output, host, true)
            BAT.get_samples!(device_output, device, true)
        end
        BAT.finish_output!!(device_output, device, true)
        @test all(map(approx_same, host_output, device_output))
        # The output has been copied already:
        BAT.finish_output!!(device_output, device, true)
        @test all(map(approx_same, host_output, device_output))

        # Output that an iteration doesn't store must not reach the output of
        # a later one that runs out of time before its first step:
        states = host_and_device_states(target, x_init; no_tuning...)
        states = map(state -> iterate_chain(nothing, state, 5), states)
        outputs = map(BAT._empty_chain_outputs, states)
        states = map((output, state) -> iterate_chain(output, state, 5; max_time = 0), outputs, states)
        @test all(isempty, outputs[2]) && all(map(approx_same, outputs...))

        # Large walker ensembles have shorter output blocks:
        block_size(n, k) = size(BAT._device_output_block(DensitySampleVector(v = nestedview(JLArray(zeros(n, k))), logd = JLArray(zeros(k)))).logd, 2)
        @test block_size(2, 10) > block_size(20, 10^4) > 1
        @test block_size(200, 10^5) == 1

        # The draws of a device chain come from its compute unit and are
        # reproducible:
        algorithm = TransformedMCMC(; pretransform = DoNotTransform(), nwalkers = 5, no_tuning...)
        function device_output_from_seed(seed)
            state = BAT.MCMCState(algorithm, target, 1, x_init, BATContext(rng = rootrng(seed), cunit = device_cunit))
            @test get_compute_unit(state.chain_state.step_rngs) == device_cunit
            output = BAT._empty_chain_outputs(state)
            iterate_chain(output, state, 20)
            return output
        end
        @test device_output_from_seed(1) == device_output_from_seed(1)
        @test device_output_from_seed(1) != device_output_from_seed(2)
    end

    @testset "invalid density values on devices" begin
        x_init = nestedview(randn(Xoshiro(1), 3, 5) ./ 10)
        iterate_chain(state) = (output = BAT._empty_chain_outputs(state); BAT.mcmc_iterate!!(output, state; max_nsteps = 50, nonzero_weights = false); output)

        # Chains on devices throw the same exception as chains on the host,
        # but not before the end of an output block:
        for invalid_value in (Inf, NaN)
            likelihood = logfuncdensity(x -> x[1] > 2 ? invalid_value : -x[1]^2 / 2)
            target = PosteriorMeasure(likelihood, MeasureBase.StdNormal()^3)
            for block_nsteps in (1, 20, nothing)
                exceptions = map(host_and_device_states(target, x_init; block_nsteps)) do state
                    try iterate_chain(state) catch err; err end
                end
                @test all(err -> err isa BAT.EvalException, exceptions)
                @test exceptions[1].v ≈ exceptions[2].v && get_compute_unit(exceptions[2].v) isa CPUnit
                @test exceptions[1].ret === exceptions[2].ret === invalid_value
            end

            algorithm = TransformedMCMC(pretransform = DoNotTransform(), nwalkers = 5)
            x_invalid = nestedview(fill(3.0, 3, 5))
            @test_throws BAT.EvalException BAT.MCMCState(algorithm, target, 1, x_invalid, BATContext(cunit = device_cunit))
        end

        # Densities that are NaN at non-finite variates are not an error:
        proposal = RandomWalk(proposaldist = Normal(0, 1e308))
        target = batmeasure(MvNormal(zeros(3), I(3)))
        states = host_and_device_states(target, x_init; proposal, adaptive_transform = BAT.NoAdaptiveTransform())
        outputs = map(iterate_chain, states)
        @test any(samples -> any(x -> !all(isfinite, x), samples.v), outputs[2])
        @test all(map(approx_same, outputs...))
    end

    @testset "RAM tuning on devices" begin
        target = batmeasure(MvNormal([0.5, -0.5, 1.0], [2.0 0.6 0.0; 0.6 1.0 0.3; 0.0 0.3 1.5]))
        # Compares the factors including the zeros above the diagonal, which
        # matrix products on devices rely on:
        same_transform(f, g) = Array(parent(f.A)) ≈ Array(parent(g.A)) && Array(f.b) ≈ Array(g.b)
        on_host(f) = MulAdd(LowerTriangular(Matrix(f.A)), f.b)

        # Transform and samples follow those of a chain on the host:
        for nwalkers in (1, 5)
            host, device = host_and_device_states(target, nestedview(randn(Xoshiro(2), 3, nwalkers)))
            f_init = on_host(host.chain_state.f_transform)
            outputs = map(BAT._empty_chain_outputs, (host, device))
            host, device = map((output, state) -> BAT.mcmc_iterate!!(output, state; max_nsteps = 100), outputs, (host, device))
            @test all(map(approx_same, outputs...))
            f_host, f_device = on_host(host.chain_state.f_transform), device.chain_state.f_transform
            @test same_transform(f_host, f_device) && !same_transform(f_host, f_init)
            @test approx_same(BAT.current_sample_z(host.chain_state), BAT.current_sample_z(device.chain_state))

            # Tuning has ended after finalization:
            device = BAT.mcmc_iterate!!(nothing, BAT.mcmc_tuning_finalize!!(device); max_nsteps = 5)
            @test device.chain_state.f_transform === f_device
        end

        # Walkers with infinite innovations are ignored, like walkers that
        # don't move:
        _, device = host_and_device_states(target, nestedview(zeros(3, 4)))
        (; chain_state, trafo_tuner_state) = device
        tuned(f, E, X_proposed) = first(BAT._tune_device_transform!!(
            f, trafo_tuner_state, chain_state.proposal, JLArray(E), JLArray(X_proposed), JLArray([0.6, 1.0, 0.0, 0.4])
        ))
        f, E = chain_state.f_transform, randn(Xoshiro(3), 3, 4)
        E_zero, E_inf = copy(E), copy(E)
        E_zero[:, 3] .= 0
        E_inf[2, 3] = Inf
        @test same_transform(tuned(f, E_zero, E_zero), tuned(f, E_inf, E_inf))
        @test !same_transform(tuned(f, E_inf, E_inf), f)

        # The factor depends on the directions of the innovations only, which
        # may be tiny in single precision:
        f32 = MulAdd(LowerTriangular(JLArray(Float32[1 0 0; 0.5 1 0; 0 0.3 1])), JLArray(zeros(Float32, 3)))
        E32 = Float32.(E)
        @test same_transform(tuned(f32, 1f-20 .* E32, E32), tuned(f32, E32, E32))
        @test !same_transform(tuned(f32, E32, E32), f32)
    end
end
