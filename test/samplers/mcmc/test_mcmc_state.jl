# This file is a part of BAT.jl, licensed under the MIT License (MIT).

using BAT
using Test

using Accessors, ArraysOfArrays, Distributions, LinearAlgebra, Random
using DensityInterface: logdensityof
using JLArrays
import GPUArraysCore
using AffineMaps: MulAdd
using StaticArrays: SMatrix
using HeterogeneousComputing: get_compute_unit, get_gencontext, rootrng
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
        x_init = nestedview(randn(Xoshiro(1), n, k))
        context = BATContext(precision = Float32, cunit = device_cunit)
        algorithm(; kwargs...) = TransformedMCMC(; pretransform = DoNotTransform(), nwalkers = k, kwargs...)

        # Walker positions, transform and density values live on the compute
        # unit of the context and have its precision, given a target with
        # that precision:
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
end
