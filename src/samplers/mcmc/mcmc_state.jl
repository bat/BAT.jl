# This file is a part of BAT.jl, licensed under the MIT License (MIT).

# TODO: MD, use Accessors.jl to make immutable
"""
    MCMCChainState

*Experimental feature, not part of stable public API.*

State of a MCMC chain.
"""
mutable struct MCMCChainState{
    OUT, # DensitySampleVector on the host, see mcmc_device.jl for other compute units
    M<:AbstractMeasure,
    SR<:AbstractRNG,
    FT<:Function,
    P<:MCMCProposalState,
    WS<:AbstractMCMCWeightingScheme,
    SVX<:DensitySampleVector,
    SVZ<:DensitySampleVector,
    AV<:AbstractVector{Bool},
    NS<:AbstractVector{Int64},
    CTX<:BATContext
} <: MCMCIterator
    target::M
    proposal::P
    f_transform::FT
    weighting::WS
    current::@NamedTuple{x::SVX, z::SVZ}
    proposed::@NamedTuple{x::SVX, z::SVZ}
    output::OUT
    accepted::AV
    walker_order::Vector{Int}
    info::MCMCChainStateInfo
    step_rngs::SR
    nattempts::Vector{Int64}
    nsamples::NS
    stepno::Int64
    context::CTX
end
export MCMCChainState

_contains_hamiltonian_mc(proposal::MCMCProposal) =
    proposal isa HamiltonianMC ||
    (proposal isa MCMCMultiProposal && any(_contains_hamiltonian_mc, proposal.proposals))

function MCMCChainState(
    samplingalg::TransformedMCMC,
    target::AbstractMeasure,
    chainid::Integer,
    x_init::AbstractVector{PV},
    context::BATContext
) where {P<:Real, PV<:AbstractVector{P}}
    _validate_mcmc_proposal_configuration(samplingalg.proposal, samplingalg.proposal_tuning)
    cunit = get_compute_unit(context)
    is_host_unit(cunit) || _check_device_mcmc_support(samplingalg)

    target_unevaluated = unevaluated(target)

    if _contains_hamiltonian_mc(samplingalg.proposal) && samplingalg.sample_weighting isa ARPWeighting
        throw(ArgumentError(
            "ARPWeighting is not valid for HamiltonianMC: the NUTS acceptance statistic is a trajectory average, not the selection probability of the returned state"
        ))
    end

    rng = _keyed_rng(get_rng(context))
    step_rngs = subrng(rng, :step)

    f = init_adaptive_transform(samplingalg.adaptive_transform, target, x_init, context)
    f_inv = inverse(f)
    proposal = _create_proposal_state(samplingalg.proposal, target_unevaluated, context, x_init, f, rng)
    z_init = VectorOfSimilarVectors(f_inv.(x_init))
    ladj_c = _transform_ladj(f)

    # The transform and the walker positions are initialized on the host, the
    # chain then lives on the compute unit of the context:
    if is_host_unit(cunit)
        return _mcmc_chain_state(
            samplingalg, target_unevaluated, chainid, x_init, z_init, f, ladj_c, proposal, step_rngs, context
        )
    else
        T = get_precision(context)
        return _mcmc_chain_state(
            samplingalg, adapt(cunit, target_unevaluated), chainid,
            _device_batch(cunit, T, x_init), _device_batch(cunit, T, z_init), _device_transform(cunit, T, f),
            convert(T, ladj_c), proposal, _device_rng(cunit, step_rngs), context
        )
    end
end

function _mcmc_chain_state(
    samplingalg::TransformedMCMC,
    target_unevaluated::AbstractMeasure,
    chainid::Integer,
    x_init::AbstractVector{<:AbstractVector{<:Real}},
    z_init::AbstractVector{<:AbstractVector{<:Real}},
    f,
    ladj_c::Union{Real,Nothing},
    proposal::MCMCProposalState,
    step_rngs::AbstractRNG,
    context::BATContext
)
    n_walkers = length(x_init)

    logd_x_init = BAT.checked_logdensities(target_unevaluated, x_init)
    logd_z_init = isnothing(ladj_c) ?
        logdensities(MeasureBase.pullbck(f, target_unevaluated), z_init) :
        logd_x_init .+ ladj_c

    W = mcmc_weight_type(samplingalg.sample_weighting)

    sample_weights_curr = fill!(similar(logd_x_init, W), zero(W))
    sample_info_curr = MCMCSampleID[MCMCSampleID(Int32(chainid), Int32(i), one(Int32), zero(Int64), get_active_proposal_idx(proposal), true) for i in 1:n_walkers]
    sample_aux_curr = fill(nothing, n_walkers)

    current_x_init = DensitySampleVector(
        v = x_init,
        logd = logd_x_init,
        weight = sample_weights_curr,
        info = sample_info_curr,
        aux = sample_aux_curr
    )
    current_z_init = DensitySampleVector(
        v = z_init,
        logd = logd_z_init,
        weight = deepcopy(sample_weights_curr),
        info = deepcopy(sample_info_curr),
        aux = deepcopy(sample_aux_curr)
    )

    prop_locs_init = deepcopy(x_init)
    prop_logds_init = deepcopy(logd_x_init)
    sample_weights_prop = deepcopy(sample_weights_curr)
    sample_info_prop = deepcopy(sample_info_curr) 
    sample_aux_prop = fill(nothing, n_walkers)

    proposed_init = DensitySampleVector(
        v = prop_locs_init,
        logd = prop_logds_init,
        weight = sample_weights_prop,
        info = sample_info_prop,
        aux = sample_aux_prop
    )

    current = (x = current_x_init, z = current_z_init)
    proposed = (x = proposed_init, z = deepcopy(current_z_init))
    output = is_host_unit(get_compute_unit(context)) ? deepcopy(current_x_init) : _device_output_block(current_x_init)
    accepted = fill!(similar(logd_x_init, Bool), false)
    walker_order = sortperm(
        eachindex(sample_info_curr); by = i -> sample_info_curr[i].walkerid,
    )

    stepno::Int64 = 0
    cycle::Int32 = 0

    n_proposals = proposal isa MultiProposalState ? length(proposal.proposal_states) : 1
    nattempts = zeros(Int64, n_proposals)
    nsamples = fill!(allocate_array(get_compute_unit(context), Int64, n_proposals), 0)

    # The stored target is evaluated in the sampling hot loop, so it must be
    # a bare measure. Knowledge attached to the given target (samples,
    # approximations, see EvaluatedMeasure) is consumed upstream by the
    # initial-value generation; the adaptive transform initialization
    # currently sees only the initial positions:
    state = MCMCChainState(
        target_unevaluated,
        proposal,
        f,
        samplingalg.sample_weighting,
        current,
        proposed, 
        output, 
        accepted,
        walker_order,
        MCMCChainStateInfo(chainid, cycle, false, false),
        step_rngs,
        nattempts,
        nsamples,
        stepno,
        context
    )

    state
end

get_proposal(state::MCMCChainState) = state.proposal

mcmc_target(state::MCMCChainState) = state.target

get_context(state::MCMCChainState) = state.context

mcmc_info(state::MCMCChainState) = state.info

nsamples(state::MCMCChainState) = sum(state.nsamples)

detailed_nsamples(state::MCMCChainState) = state.nsamples

nsteps(state::MCMCChainState) = state.stepno

nwalkers(state::MCMCChainState) = length(state.current.x.v)

current_sample(state::MCMCChainState) = state.current.x

proposed_sample(state::MCMCChainState) = state.proposed.x

current_sample_z(state::MCMCChainState) = state.current.z

proposed_sample_z(state::MCMCChainState) = state.proposed.z

sample_type(state::MCMCChainState) = eltype(state.current.x)


mcmc_target(state::MCMCState) = mcmc_target(state.chain_state)

nsamples(state::MCMCState) = nsamples(state.chain_state)

nsteps(state::MCMCState) = nsteps(state.chain_state)

nwalkers(state::MCMCState) = nwalkers(state.chain_state)


_empty_DensitySampleVector(state::MCMCState) =  _empty_DensitySampleVector(state.chain_state)

function _empty_DensitySampleVector(chain_state::MCMCChainState)
    return DensitySampleVector(sample_type(chain_state), totalndof(varshape(mcmc_target(chain_state))))
end


_empty_chain_outputs(state::MCMCState) = _empty_chain_outputs(state.chain_state)

function _empty_chain_outputs(chain_state::MCMCChainState)
    # One independent output vector per walker - fill would alias a single object:
    return [_empty_DensitySampleVector(chain_state) for _ in 1:nwalkers(chain_state)]
end

function eff_acceptance_ratio(chain_state::MCMCChainState)
    active_proposal = get_active_proposal(chain_state.proposal)
    return nsamples(chain_state) / (nsteps(chain_state) * nwalkers(chain_state))
end

detailed_eff_acceptance_ratio(state::MCMCChainState) = state.nsamples ./ state.nattempts


function mcmc_step!!(mcmc_state::MCMCState)
    chain_state = mcmc_state.chain_state
    chain_state.stepno += 1

    (;proposal, stepno) = chain_state

    step_rng = _mcmc_step_rng(chain_state)

    chain_state.proposal, _ = next_proposal!!(step_rng, proposal, stepno)
    mcmc_state_new, step_info = _mcmc_propose_and_tune!!(mcmc_state, chain_state.proposal, step_rng)

    chain_state = mcmc_state_new.chain_state

    (;proposal, current, proposed, accepted, output) = chain_state

    active_prop_idx = get_active_proposal_idx(proposal)
    chain_state.nattempts[active_prop_idx] += length(accepted)
    chain_state.nsamples[active_prop_idx] += sum(accepted)

    # Set weights according to acceptance
    delta_w_current, w_proposed = mcmc_weight_values(chain_state.weighting, step_info.p_accept, accepted)

    current.x.weight .+= delta_w_current
    current.z.weight .+= delta_w_current

    proposed.x.weight .= w_proposed
    proposed.z.weight .= w_proposed

    # Mark the proposed samples as accepted or rejected:
    proposed.x.info .= _step_sampleid.(current.x.info, chain_state.stepno, active_prop_idx, accepted)
    proposed.z.info .= proposed.x.info

    # Save current points to output if they will be overwritten, and save rejected proposed points
    _select_samples!(output, accepted, current.x, proposed.x)

    # Overwrite current points with accepted proposed points
    _select_samples!(current.x, accepted, proposed.x, current.x)
    _select_samples!(current.z, accepted, proposed.z, current.z)

    chain_state = mcmc_state_new.chain_state
    mcmc_state_final = @set mcmc_state_new.chain_state = chain_state

    return mcmc_state_final
end

# The id of the sample that a walker proposes in a step:
_step_sampleid(current::MCMCSampleID, stepno::Integer, proposalid::Integer, accepted::Bool) =
    MCMCSampleID(current.chainid, current.walkerid, current.chaincycle, stepno, proposalid, accepted)

# Sets each sample in `dest` to the sample in `a` where `mask` is true, and
# to the sample in `b` elsewhere. `dest` may be `a` or `b`:
function _select_samples!(dest::DensitySampleVector, mask::AbstractVector{Bool}, a::DensitySampleVector, b::DensitySampleVector)
    _select_variates!(dest.v, mask, a.v, b.v)
    dest.logd .= ifelse.(mask, a.logd, b.logd)
    dest.weight .= ifelse.(mask, a.weight, b.weight)
    dest.info .= ifelse.(mask, a.info, b.info)
    dest.aux .= ifelse.(mask, a.aux, b.aux)
    return dest
end

# Flat batches select whole columns:
function _select_variates!(dest::VectorOfSimilarVectors, mask::AbstractVector{Bool}, a::VectorOfSimilarVectors, b::VectorOfSimilarVectors)
    flatview(dest) .= ifelse.(mask', flatview(a), flatview(b))
    return dest
end

# Log-abs-det Jacobian of a space transformation, if it is constant
# (nothing otherwise). `false` is the type-neutral additive zero:
_transform_ladj(::Any) = nothing
_transform_ladj(::typeof(identity)) = false
_transform_ladj(f::MulAdd) = _mul_factor_ladj(f.A)
_transform_ladj(f::InvMulAdd) = (ladj = _mul_factor_ladj(f.A); isnothing(ladj) ? nothing : -ladj)

# Only for matrix-shaped factors is logabsdet the per-variate ladj; scalar
# factors act on every dimension, their ladj depends on the variate length,
# so they take the generic with_logabsdet_jacobian path:
_mul_factor_ladj(A) = ndims(A) == 2 ? first(logabsdet(A)) : nothing
_mul_factor_ladj(::Real) = nothing
_mul_factor_ladj(::UniformScaling) = nothing

# Batched transform application together with per-element LADJs. Transforms
# with a constant Jacobian are applied to the batch as a whole, with a single
# logabsdet evaluation:
function _transform_with_ladj(f, zs::AbstractVector)
    c = _transform_ladj(f)
    if isnothing(c)
        ys_ladjs = with_logabsdet_jacobian.(f, zs)
        return first.(ys_ladjs), getsecond.(ys_ladjs)
    else
        return _transform_batch(f, zs), Fill(c, length(eachindex(zs)))
    end
end


_mcmc_propose_and_tune!!(state, proposal::MCMCProposalState, step_rng) =
    _mcmc_propose_and_tune!!(state, proposal, step_rng, Val(1))

function _mcmc_propose_and_tune!!(state, proposal, step_rng, i::Val{I}) where {I}
    active = get_active_proposal(proposal, i)
    chain, active_new, step_info = mcmc_propose!!(state.chain_state, active, step_rng)
    chain = @set chain.proposal = update_active_proposal!!(proposal, active_new, i)
    state_new = @set state.chain_state = chain
    return mcmc_tune_post_step!!(state_new, active, step_info), step_info
end

@inline function mcmc_propose!!(chain_state::MCMCChainState, proposal::SMP,
    step_rng::AbstractRNG) where {SMP<:SimpleMCMCProposalState}
    (; target, f_transform, current) = chain_state

    current_z = current.z.v
    logd_z_current = current.z.logd

    walker_draws = _walker_draws(proposal, chain_state, step_rng)

    z_proposed, hastings_correction = mcmc_propose_transition(current_z, proposal, walker_draws)

    x_proposed, ladj = _transform_with_ladj(f_transform, z_proposed)

    chain_state.proposed.x.v .= x_proposed
    chain_state.proposed.z.v .= z_proposed

    # The walker positions are evaluated from the chain state's buffer, whose
    # flat storage lets the target evaluate the whole batch at once:
    logd_x_proposed = BAT.checked_logdensities(target, chain_state.proposed.x.v)
    logd_z_proposed::typeof(logd_x_proposed) = logd_x_proposed .+ ladj

    chain_state.proposed.x.logd .= logd_x_proposed
    chain_state.proposed.z.logd .= logd_z_proposed

    log_accept_ratio = logd_z_proposed - logd_z_current + hastings_correction
    p_accept = _acceptance_probability.(log_accept_ratio)
    accepted = _walker_uniforms(walker_draws) .< p_accept

    chain_state.accepted .= accepted

    step_info = MCMCStepInfo(
        p_accept, _selected_z_grads(proposal, accepted), nothing, nothing, nothing,
        chain_state.walker_order,
    )
    return chain_state, proposal, step_info
end

# A proposal is rejected if the ratio is NaN:
_acceptance_probability(log_accept_ratio::Real) = ifelse(
    isnan(log_accept_ratio), zero(log_accept_ratio), clamp(exp(log_accept_ratio), zero(log_accept_ratio), one(log_accept_ratio))
)

# Each step draws from one child of the chain's step stream root, identified
# by cycle and step number, so the draws of a step depend on the chain's key
# and the step's position only, not on earlier draws. The selection of the
# active proposal draws from it first:
_mcmc_step_rng(chain_state::MCMCChainState) =
    subrng(chain_state.step_rngs, chain_state.info.cycle, chain_state.stepno)

# A walker's own child of the step RNG, identified by the walker id:
_walker_rng(step_rng::AbstractRNG, info::MCMCSampleID) = subrng(step_rng, info.walkerid)

# The random draws of the walkers within a step. `_walker_variates` and
# `_walker_uniforms` return one draw per walker, in the storage order of the
# walkers. A walker gets the same draws wherever it is stored.

# Draws for all walkers in one call from the step RNG, the variates of a
# proposal first, then the acceptance uniforms. Batches are drawn in the
# order of the walker ids, `walker_rank` is the position of each stored
# walker in that order:
struct _BatchedWalkerDraws{C<:GenContext}
    genctx::C
    walker_rank::Vector{Int}
end

# Draws of each walker from its own child of the step RNG:
struct _PerWalkerDraws{C<:GenContext}
    genctxs::Vector{C}
end

# Proposals that draw their random numbers for all walkers at once, as one
# variate per walker via `_walker_variates`, declare batched draws. Other
# proposals get one random stream per walker:
_draws_batched(::MCMCProposalState) = false

function _walker_draws(proposal::MCMCProposalState, chain_state::MCMCChainState, step_rng::AbstractRNG)
    genctx(rng) = get_gencontext(set_rng(chain_state.context, rng))
    if _draws_batched(proposal)
        return _BatchedWalkerDraws(genctx(step_rng), invperm(chain_state.walker_order))
    else
        return _PerWalkerDraws([genctx(_walker_rng(step_rng, info)) for info in chain_state.current.x.info])
    end
end

# Brings draws for the walkers from the order of the walker ids into storage
# order, with the walkers along the last dimension:
_in_storage_order(X::AbstractVector, walker_rank) = walker_rank == eachindex(X) ? X : X[walker_rank]
_in_storage_order(X::AbstractMatrix, walker_rank) = walker_rank == axes(X, 2) ? X : X[:, walker_rank]

_walker_variates(draws::_BatchedWalkerDraws, μ::AbstractMeasure) =
    _in_storage_order(rand(draws.genctx, μ^length(draws.walker_rank)), draws.walker_rank)

_walker_variates(draws::_PerWalkerDraws, μ::AbstractMeasure) =
    _canonical_batch(map(genctx -> rand(genctx, μ), draws.genctxs))

# Standard normal variates, `n` for each walker, as the columns of a matrix:
_walker_randn(draws::_BatchedWalkerDraws, n::Integer) =
    _in_storage_order(randn(draws.genctx, (n, length(draws.walker_rank))), draws.walker_rank)

_walker_randn(draws::_PerWalkerDraws, n::Integer) = stack(genctx -> randn(genctx, n), draws.genctxs)

_walker_uniforms(draws::_BatchedWalkerDraws) =
    _in_storage_order(rand(draws.genctx, length(draws.walker_rank)), draws.walker_rank)

_walker_uniforms(draws::_PerWalkerDraws) = map(rand, draws.genctxs)

_logical_walker_order(chain_state::MCMCChainState) = chain_state.walker_order

function _ordered_walker_sum(values, walker_order)
    result = zero(eltype(values))
    # Fixed order preserves reproducible sums.
    @inbounds for i in walker_order
        result += values[i]
    end
    return result
end

function _ordered_walker_sum_and_sqsum(values, walker_order)
    value_sum = zero(eltype(values))
    value_sqsum = zero(eltype(values))
    # Fixed order preserves reproducible sums.
    @inbounds for i in walker_order
        value = values[i]
        value_sum += value
        value_sqsum += abs2(value)
    end
    return value_sum, value_sqsum
end

# Proposals that compute z-space log-density gradients report the
# gradients at the selected (post-accept/reject) states, others nothing:
_selected_z_grads(::MCMCProposalState, ::AbstractVector{Bool}) = nothing

function next_cycle!(chain_state::MCMCChainState)
    n_walkers = nwalkers(chain_state)
    walker_info = chain_state.current.x.info

    chain_state.info = MCMCChainStateInfo(chain_state.info.id,
                                          chain_state.info.cycle + 1,
                                          chain_state.info.tuned,
                                          chain_state.info.converged
                                          )
    chain_state.nattempts .= 0
    chain_state.nsamples .= 0
    chain_state.stepno = 0

    proposal = chain_state.proposal
    info = chain_state.info

    new_current_info_vec = [MCMCSampleID(
        info.id,
        walker_info[i].walkerid,
        info.cycle,
        zero(Int64),
        get_active_proposal_idx(proposal),
        true
        ) for i in 1:n_walkers]
    chain_state.current.x.info .= new_current_info_vec
    chain_state.current.z.info .= new_current_info_vec

    new_proposed_info_vec = [MCMCSampleID(
        info.id,
        walker_info[i].walkerid,
        info.cycle,
        zero(Int64),
        get_active_proposal_idx(proposal),
        false
        ) for i in 1:n_walkers]
    chain_state.proposed.x.info .= new_proposed_info_vec
    chain_state.proposed.z.info .= new_proposed_info_vec

    chain_state
end

function next_cycle!(state::MCMCState)
    next_cycle!(state.chain_state)
end

# This assumes 'appendable' to be a vector of appendables that respectively hold the samples for each walker
function get_samples!(appendable, chain_state::MCMCChainState, nonzero_weights::Bool)::typeof(appendable)
    chain_output = chain_state.output
    viable_samples = nonzero_weights ? findall(chain_output.weight .> 0) : eachindex(chain_output)

    for i in viable_samples
        # If last sample in appendable[i] is equal to the new sample increment its weight, otherwise append new sample
        checked_push!(appendable[i], chain_output[i])
    end

    appendable
end

function get_samples!(appendable, mcmc_state::MCMCState, nonzero_weights::Bool)::typeof(appendable)
    get_samples!(appendable, mcmc_state.chain_state, nonzero_weights)
end


# Host chains leave their output to `get_samples!` after each step, there is
# nothing left to fetch when an iteration ends:
finish_output!!(::Any, ::MCMCState, ::Bool) = nothing


# TDOD: MD, make properly !!
function flush_samples!!(chain_state::MCMCChainState)
    (;current, output) = chain_state

    output[:] = @view current.x[:]
    # x- and z-side weights must stay in sync:
    current.x.weight .= 0
    current.z.weight .= 0

    return chain_state
end

function flush_samples!!(mcmc_state::MCMCState)
    new_mcmc_state = @set mcmc_state.chain_state = flush_samples!!(mcmc_state.chain_state)
    return new_mcmc_state
end


function mcmc_update_z_position!!(mcmc_state::MCMCState)
    chain_state_new = mcmc_update_z_position!!(mcmc_state.chain_state)

    mcmc_state_new = @set mcmc_state.chain_state = chain_state_new
    return mcmc_state_new
end

function mcmc_update_z_position!!(mc_state::MCMCChainState)
    f_inv = inverse(mc_state.f_transform)

    current_z_new = _transform_dsv!!(f_inv, mc_state.current.z, mc_state.current.x)
    proposed_z_new = _transform_dsv!!(f_inv, mc_state.proposed.z, mc_state.proposed.x)

    mc_state_new::typeof(mc_state) = @set mc_state.current.z = current_z_new
    mc_state_new = @set mc_state_new.proposed.z = proposed_z_new

    return mc_state_new
end

# TODO: MD, Discuss:
# When using different Tuners for proposal and transformation, which should be applied first? 
# And if the z-position changes during the transformation tuning, should the proposal Tuner run on the updated z-position?
function mcmc_tuning_init!!(state::MCMCState, max_nsteps::Integer)
    # TODO: mcmc_tuning_init!! should support immutable tuners and states and return the new objects
    mcmc_trafo_tuning_init!!(state.trafo_tuner_state, state.chain_state, max_nsteps)
    mcmc_proposal_tuning_init!!(state.proposal_tuner_state, state.chain_state, max_nsteps)
end

function mcmc_tuning_reinit!!(state::MCMCState, max_nsteps::Integer)
    # TODO: mcmc_tuning_reinit!! should support immutable tuners and states and return the new objects
    mcmc_trafo_tuning_reinit!!(state.trafo_tuner_state, state.chain_state, max_nsteps)
    mcmc_proposal_tuning_reinit!!(state.proposal_tuner_state, state.chain_state, max_nsteps)
end

function mcmc_tuning_postinit!!(state::MCMCState, samples::AbstractVector{<:DensitySampleVector})
    # TODO: mcmc_tuning_postinit!! should support immutable tuners and states and return the new objects
    mcmc_trafo_tuning_postinit!!(state.trafo_tuner_state, state.chain_state, samples)
    mcmc_proposal_tuning_postinit!!(state.proposal_tuner_state, state.chain_state, samples)
end

# TODO: MD, when should the z-position be updated? Before or after the proposal tuning?
function mcmc_tune_post_cycle!!(state::MCMCState, samples::AbstractVector{<:DensitySampleVector})
    proposal_tuner_state = state.proposal_tuner_state
    f_transform_tuned, trafo_tuner_state_new, chain_state_trafo_tuned = mcmc_tune_trafo_post_cycle!!(
        state.chain_state.f_transform,
        state.trafo_tuner_state,
        state.chain_state,
        state.chain_state.proposal,
        samples
    )

    # Only an actual transform change requires the (comparatively expensive)
    # proposal-target rebuild and z-position remap; transform tuners signal
    # "no change" by returning the identical transform object:
    if f_transform_tuned !== chain_state_trafo_tuned.f_transform
        chain_state_trafo_tuned = @set chain_state_trafo_tuned.f_transform = f_transform_tuned
        proposal = chain_state_trafo_tuned.proposal
        proposal = set_proposal_transform!!(proposal, chain_state_trafo_tuned)
        chain_state_trafo_tuned = @set chain_state_trafo_tuned.proposal = proposal
        chain_state_trafo_tuned = mcmc_update_z_position!!(chain_state_trafo_tuned)
        if transform_change_restarts_stepsize(trafo_tuner_state_new)
            proposal, proposal_tuner_state, chain_state_trafo_tuned = mcmc_proposal_transform_committed!!(
                proposal, proposal_tuner_state, chain_state_trafo_tuned
            )
        end
    else
        proposal = chain_state_trafo_tuned.proposal
    end

    proposal_state_new, proposal_tuner_state_new, chain_state_new = mcmc_tune_proposal_post_cycle!!(
        proposal,
        proposal_tuner_state,
        chain_state_trafo_tuned,
        samples
    )

    α = eff_acceptance_ratio(chain_state_new)

    logds = [walker_smpls.logd for walker_smpls in samples]
    max_log_posterior = maximum(Iterators.flatten(logds), init = -Inf)

    tuning_success = get_tuning_success(chain_state_new, proposal_state_new, proposal_tuner_state_new)

    if tuning_success
        chain_state_new.info = MCMCChainStateInfo(chain_state_new.info, tuned = true)
        @debug "MCMC chain $(chain_state_new.info.id) tuned, acceptance ratio = $(Float32(α)), max. log posterior = $(Float32(max_log_posterior))"
    else
        chain_state_new.info = MCMCChainStateInfo(chain_state_new.info, tuned = false)
        @debug "MCMC chain $(chain_state_new.info.id) *not* tuned, acceptance ratio = $(Float32(α)), max. log posterior = $(Float32(max_log_posterior))"
    end

    chain_state_final = @set chain_state_new.proposal = proposal_state_new

    mcmc_state_cs = @set state.chain_state = chain_state_final
    mcmc_state_tt = @set mcmc_state_cs.trafo_tuner_state = trafo_tuner_state_new
    mcmc_state_pt = @set mcmc_state_tt.proposal_tuner_state = proposal_tuner_state_new

    return mcmc_state_pt
end

function mcmc_tune_post_step!!(state::MCMCState, proposal::MCMCProposalState, step_info::MCMCStepInfo)
    proposal_tuning_was_paused =
        transform_tuning_pauses_proposal(state.trafo_tuner_state)
    f_transform_tuned, trafo_tuner_state_new, chain_state_trafo_tuned = mcmc_tune_trafo_post_step!!(
        state.chain_state.f_transform,
        state.trafo_tuner_state,
        state.chain_state,
        proposal,
        state.chain_state.current,
        state.chain_state.proposed,
        step_info
    )

    # Only an actual transform change requires the (comparatively expensive)
    # proposal-target rebuild and z-position remap; transform tuners signal
    # "no change" by returning the identical transform object:
    stepsize_restart = false
    if f_transform_tuned !== chain_state_trafo_tuned.f_transform
        chain_state_trafo_tuned = @set chain_state_trafo_tuned.f_transform = f_transform_tuned
        proposal = chain_state_trafo_tuned.proposal
        proposal = set_proposal_transform!!(proposal, chain_state_trafo_tuned)
        chain_state_trafo_tuned = @set chain_state_trafo_tuned.proposal = proposal
        chain_state_trafo_tuned = mcmc_update_z_position!!(chain_state_trafo_tuned)
        stepsize_restart = transform_change_restarts_stepsize(trafo_tuner_state_new)
    else
        proposal = chain_state_trafo_tuned.proposal
    end

    proposal_state_new, proposal_tuner_state_new, chain_state_new = if stepsize_restart
        # The step statistic was generated under the old geometry, discard it:
        mcmc_proposal_transform_committed!!(
            proposal,
            state.proposal_tuner_state,
            chain_state_trafo_tuned,
            trafo_tuner_state_new,
        )
    elseif proposal_tuning_was_paused ||
            transform_tuning_pauses_proposal(trafo_tuner_state_new)
        proposal, state.proposal_tuner_state, chain_state_trafo_tuned
    else
        mcmc_tune_proposal_post_step!!(
            proposal,
            state.proposal_tuner_state,
            chain_state_trafo_tuned,
            step_info
        )
    end

    chain_state_final = @set chain_state_new.proposal = proposal_state_new

    # TODO: MD, inelegant, use AccessorsExtra.jl to set several fields at once? https://github.com/JuliaAPlavin/AccessorsExtra.jl
    mcmc_state_cs = @set state.chain_state = chain_state_final
    mcmc_state_tt = @set mcmc_state_cs.trafo_tuner_state = trafo_tuner_state_new
    mcmc_state_pt = @set mcmc_state_tt.proposal_tuner_state = proposal_tuner_state_new

    return mcmc_state_pt
end

function mcmc_tuning_finalize!!(mcmc_state::MCMCState)
    f_old = mcmc_state.chain_state.f_transform
    f_new, trafo_tuner_state_new, chain_state_new = mcmc_trafo_tuning_finalize!!(
        f_old,
        mcmc_state.trafo_tuner_state,
        mcmc_state.chain_state
    )
    # A finalizer may rebuild the transform object, but it must represent
    # the same map of the same type: finalization runs none of the
    # transform-commit synchronization (no z-remap, no proposal-target
    # rebind, no step-size restart), so geometry changes are only valid
    # through the commit path during tuning:
    typeof(f_new) === typeof(f_old) || throw(ErrorException(
        "Transform tuner finalization must not change the transform type ($(typeof(f_old)) -> $(typeof(f_new))), geometry changes must go through the transform-commit path during tuning"
    ))
    @reset chain_state_new.f_transform = f_new

    proposal_new, proposal_tuner_state_new, chain_state_final = mcmc_proposal_tuning_finalize!!(
        chain_state_new.proposal,
        mcmc_state.proposal_tuner_state,
        chain_state_new
    )

    @reset chain_state_final.proposal = proposal_new

    # Tuning ends here for good: freezing the tuner states makes
    # post-tuning stabilization and retained sampling run a fixed kernel,
    # the transform and proposal parameters no longer adapt:
    @reset mcmc_state.trafo_tuner_state = FrozenMCMCTransformTunerState()
    @reset mcmc_state.proposal_tuner_state = FrozenMCMCProposalTunerState()
    @reset mcmc_state.chain_state = chain_state_final

    return mcmc_state
end


# Chain `id` draws from its own child stream of the run's root RNG, see
# `_run_context`:
function _construct_mcmc_state(
    samplingalg::TransformedMCMC,
    target::AbstractMeasure,
    id::Integer,
    initval_alg::InitvalAlgorithm,
    run_context::BATContext
)
    new_context = set_rng(run_context, subrng(get_rng(run_context), :chain, id))
    v_init = bat_ensemble_initvals(target, initval_alg, samplingalg.nwalkers, new_context)
    return MCMCState(samplingalg, target, Int32(id), v_init, new_context)
end

_gen_mcmc_states(
    samplingalg::TransformedMCMC,
    target::AbstractMeasure,
    ids::AbstractRange{<:Integer},
    initval_alg::InitvalAlgorithm,
    run_context::BATContext
) = [_construct_mcmc_state(samplingalg, target, id, initval_alg, run_context) for id in ids]
