# This file is a part of BAT.jl, licensed under the MIT License (MIT).



# Draw a random init point for each walker for each chain
# And let the chains run for nsteps_init steps and unviable walkers get a new random position and let their chains run until 
# Leave the chains with viable walkers as is 
# strict lets the init fail if nothing moves

"""
    struct MCMCRetryInit <: MCMCInitAlgorithm

MCMC initialization strategy that keeps all chains and walkers.

Runs a few steps from the initial values. Walkers that are at a position
with zero probability density afterwards start again from new initial
values, for at most `max_init_tries` rounds.

Constructors:

* ```$(FUNCTIONNAME)(; fields...)```

Fields:

$(TYPEDFIELDS)
"""
@with_kw struct MCMCRetryInit <: MCMCInitAlgorithm
    max_init_tries::Int64 = 20
    nsteps_init::Int64 = 250
    initval_alg::InitvalAlgorithm = InitFromTarget()
    strict::Bool = true

    function MCMCRetryInit(max_init_tries, nsteps_init, initval_alg, strict)
        @argcheck max_init_tries > 0
        new(max_init_tries, nsteps_init, initval_alg, strict)
    end
end

export MCMCRetryInit

# TODO: MD, could be generalized for different initalgs?
function apply_trafo_to_init(f_transform::Function, initalg::MCMCRetryInit)
    MCMCRetryInit(
    initalg.max_init_tries,
    initalg.nsteps_init,
    apply_trafo_to_init(f_transform, initalg.initval_alg),
    initalg.strict
    )
end


function mcmc_init!(
    samplingalg::TransformedMCMC,
    target::AbstractMeasure,
    init_alg::MCMCRetryInit,
    callback::Function,
    context::BATContext
)::NamedTuple{(:mcmc_states, :outputs), Tuple{Vector{MCMCState}, Vector{Vector{DensitySampleVector}}}}

    (;nchains, nonzero_weights) = samplingalg

    @info "MCMCRetryInit: trying to generate $nchains viable MCMC chain state(s)."

    initval_alg = init_alg.initval_alg

    run_context = _run_context(context)

    mcmc_states = _gen_mcmc_states(samplingalg, target, 1:nchains, initval_alg, run_context)
    outputs = _empty_chain_outputs.(mcmc_states)

    next_cycle!.(mcmc_states)
    mcmc_tuning_init!!.(mcmc_states, init_alg.nsteps_init)
    mcmc_states = mcmc_update_z_position!!.(mcmc_states)

    cycle::Int32 = 1

    success = false

    while !success && cycle <= init_alg.max_init_tries

        @debug "Iterating on $nchains candidate MCMC chain state(s)."

        mcmc_states = mcmc_iterate!!(
            outputs, mcmc_states;
            max_nsteps = clamp(div(init_alg.nsteps_init, 5), 10, 50),
            nonzero_weights = nonzero_weights
        )

        n_unviable_chains = 0
        for i in 1:nchains
            cs = mcmc_states[i].chain_state
            unviable_walkers = findall(
                .!isfinite.(adapt(Array, cs.current.x.logd)) .|
                (isempty.(outputs[i]) .&& (sum.(getproperty.(outputs[i], :weight)) .< 1))
            )

            if !isempty(unviable_walkers)
                n_unviable_chains += 1
                cycle >= init_alg.max_init_tries && continue

                @debug "Rerolling starting positions for $(length(unviable_walkers)) walkers in chain $i."
                chain_context = get_context(cs)
                reroll_rng = subrng(get_rng(chain_context), :reroll, cycle)
                new_v_init = VectorOfSimilarVectors(map(unviable_walkers) do walker
                    new_context = set_rng(chain_context, _walker_rng(reroll_rng, cs.current.x.info[walker]))
                    bat_initval(target, initval_alg, new_context).result
                end)
                cunit = get_compute_unit(chain_context)
                if !is_host_unit(cunit)
                    new_v_init = _device_batch(cunit, get_precision(chain_context), new_v_init)
                end
                new_logd = checked_logdensities(mcmc_target(cs), new_v_init)
                foreach(empty!, view(outputs[i], unviable_walkers))
                flatview(cs.current.x.v)[:, unviable_walkers] .= flatview(new_v_init)
                cs.current.x.logd[unviable_walkers] .= new_logd
                cs.current.x.weight[unviable_walkers] .= 0
                # Bring the z-side representation back in sync with the
                # rerolled x positions:
                mcmc_states[i] = mcmc_update_z_position!!(mcmc_states[i])
                _invalidate_mala_cache!!(mcmc_states[i].chain_state.proposal)
            end
        end

        success = n_unviable_chains == 0
        cycle += 1
    end

    init_alg.strict && !success && error("Failed to generate $nchains viable MCMC chain states")

    @info "Selected $nchains MCMC chain state(s)."

    mcmc_tuning_postinit!!.(mcmc_states, outputs)

    (mcmc_states = mcmc_states, outputs = outputs)
end
