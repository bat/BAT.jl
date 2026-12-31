# This file is a part of BAT.jl, licensed under the MIT License (MIT).

# MCMC chains whose walkers live on a compute unit other than the host.


# Chains on such compute units support a subset of the MCMC components so far:
function _check_device_mcmc_support(samplingalg::TransformedMCMC)
    (; proposal, proposal_tuning, adaptive_transform, transform_tuning, tempering, sample_weighting) = samplingalg
    _device_mcmc_requires(
        proposal isa RandomWalk && proposal.proposaldist isa Union{Normal,TDist},
        proposal, "a RandomWalk proposal with normal or t-distributed innovations"
    )
    _device_mcmc_requires(proposal_tuning isa NoMCMCProposalTuning, proposal_tuning, "NoMCMCProposalTuning")
    _device_mcmc_requires(
        adaptive_transform isa Union{NoAdaptiveTransform,TriangularAffineTransform},
        adaptive_transform, "TriangularAffineTransform or NoAdaptiveTransform"
    )
    _device_mcmc_requires(
        transform_tuning isa Union{NoMCMCTransformTuning,RAMTuning}, transform_tuning, "RAMTuning or NoMCMCTransformTuning"
    )
    _device_mcmc_requires(tempering isa NoMCMCTempering, tempering, "NoMCMCTempering")
    _device_mcmc_requires(sample_weighting isa RepetitionWeighting, sample_weighting, "RepetitionWeighting")
    return nothing
end

function _device_mcmc_requires(supported::Bool, @nospecialize(component), requirement::AbstractString)
    supported || throw(ArgumentError(
        "MCMC sampling on compute units other than the host requires $requirement, got $(nameof(typeof(component)))"
    ))
    return nothing
end


# An array on the compute unit, with real numbers of type `T`:
_cunit_array(cunit::AbstractComputeUnit, ::Type{T}, A::AbstractArray{<:Real}) where {T<:Real} =
    adapt(cunit, convert(AbstractArray{T}, A))

_device_batch(cunit::AbstractComputeUnit, ::Type{T}, X::AbstractVector{<:AbstractVector{<:Real}}) where {T<:Real} =
    nestedview(_cunit_array(cunit, T, flatview(VectorOfSimilarVectors(X))))

_device_transform(::AbstractComputeUnit, ::Type{<:Real}, ::typeof(identity)) = identity

# A dense matrix with zeros above the diagonal holds the triangular factor,
# so that products with it can also use dense matrix multiplication:
_device_transform(cunit::AbstractComputeUnit, ::Type{T}, f::MulAdd{<:LowerTriangular}) where {T<:Real} =
    MulAdd(LowerTriangular(_cunit_array(cunit, T, Matrix(f.A))), _cunit_array(cunit, T, f.b))

# `logabsdet` reads the diagonal of a triangular matrix element by element:
_mul_factor_ladj(A::LowerTriangular) =
    _is_device_unit(get_compute_unit(A)) ? sum(log ∘ abs, diag(A)) : first(logabsdet(A))

# The random draws of a step come from the compute unit of the chain as well.
# The stream keeps its key:
_device_rng(cunit::AbstractComputeUnit, rng::AbstractRNG) = rootrng(cunit, rng_streamkey(rng))


# The output of up to `size(logd, 2)` steps, on the compute unit of the chain.
# Column `j` holds the samples that the output of a host chain contains after
# the `j`-th step (or flush) in the block, and the acceptance mask of the step.
# The sample ids are created on the host when the block is completed, a
# completed block is ready to be copied to the output of the walkers:
mutable struct _DeviceOutputBlock{
    AV<:AbstractArray{<:Real,3},
    AL<:AbstractMatrix{<:AbstractFloat},
    AW<:AbstractMatrix{<:Real},
    AM<:AbstractMatrix{Bool}
}
    const v::AV
    const logd::AL
    const weight::AW
    const accepted::AM
    ncols::Int
    info::Union{Nothing,Matrix{MCMCSampleID}}
end

const _DEVICE_OUTPUT_MEMORY_BUDGET = 64 * 1024^2
const _DEVICE_OUTPUT_MAX_NSTEPS = 256

function _device_output_block(samples::DensitySampleVector)
    nbytes = sum(sizeof, (flatview(samples.v), samples.logd, samples.weight)) + length(samples)
    return _device_output_block(samples, clamp(div(_DEVICE_OUTPUT_MEMORY_BUDGET, nbytes), 1, _DEVICE_OUTPUT_MAX_NSTEPS))
end

function _device_output_block(samples::DensitySampleVector, nsteps::Integer)
    (; logd, weight) = samples
    V = flatview(samples.v)
    n_walkers = length(logd)
    return _DeviceOutputBlock(
        similar(V, (size(V)..., nsteps)), similar(logd, (n_walkers, nsteps)), similar(weight, (n_walkers, nsteps)),
        similar(logd, Bool, (n_walkers, nsteps)), 0, nothing
    )
end

_is_complete(block::_DeviceOutputBlock) = !isnothing(block.info)
_is_full(block::_DeviceOutputBlock) = block.ncols == size(block.logd, 2)

function _clear_output!(block::_DeviceOutputBlock)
    block.ncols = 0
    block.info = nothing
    return block
end

# Adds a column with the samples `a` where `mask` is true and `b` elsewhere.
# Like the output of a step on the host, a completed block is overwritten if
# it has not been fetched before the next step:
function _record_output!(block::_DeviceOutputBlock, mask::Union{Bool,AbstractVector{Bool}}, a::DensitySampleVector, b::DensitySampleVector)
    _is_complete(block) && _clear_output!(block)
    block.ncols += 1
    j = block.ncols
    view(block.v, :, :, j) .= ifelse.(mask', flatview(a.v), flatview(b.v))
    view(block.logd, :, j) .= ifelse.(mask, a.logd, b.logd)
    view(block.weight, :, j) .= ifelse.(mask, a.weight, b.weight)
    view(block.accepted, :, j) .= mask
    return block
end


# Chains that live on a compute unit other than the host. Their steps leave
# the sample ids of the chain state as they are until an output block is
# completed, and leave the z-side of the chain state out of date.
const _DeviceMCMCChainState = MCMCChainState{<:_DeviceOutputBlock}

function mcmc_step!!(mcmc_state::MCMCState{<:_DeviceMCMCChainState})
    (; chain_state, trafo_tuner_state) = mcmc_state
    chain_state.stepno += 1
    (; target, proposal, f_transform, current, proposed, accepted, output) = chain_state

    X, X_proposed = flatview(current.x.v), flatview(proposed.x.v)
    walker_draws = _walker_draws(proposal, chain_state, _mcmc_step_rng(chain_state))
    E = _draw_innovations(walker_draws, proposal.proposaldist, size(X, 1))

    # Equal to f(z .+ E) with z = inverse(f)(X), without mapping X back to z:
    X_proposed .= X .+ _linear_part(f_transform, E)
    # Not checked in each step, see `_complete_output!`:
    proposed.x.logd .= _batch_logdensities(target, proposed.x.v)

    # Rejects invalid density values:
    p_accept = _acceptance_probability.(_zero_if_invalid.(proposed.x.logd) .- current.x.logd)
    accepted .= _walker_uniforms(walker_draws) .< p_accept

    chain_state.nattempts .+= length(accepted)
    chain_state.nsamples .+= sum(accepted; dims = 1)

    # Repetition weights:
    current.x.weight .+= .!accepted
    proposed.x.weight .= accepted

    # Same selection as for chains on the host:
    _record_output!(output, accepted, current.x, proposed.x)
    _select_variates!(current.x.v, accepted, proposed.x.v, current.x.v)
    current.x.logd .= ifelse.(accepted, proposed.x.logd, current.x.logd)
    current.x.weight .= ifelse.(accepted, proposed.x.weight, current.x.weight)

    _is_full(output) && _complete_output!(chain_state, output.ncols)

    f_transform_tuned, trafo_tuner_state_new = _tune_device_transform!!(
        f_transform, trafo_tuner_state, proposal, E, X_proposed, p_accept
    )
    chain_state.f_transform = f_transform_tuned
    return @set mcmc_state.trafo_tuner_state = trafo_tuner_state_new
end

# Updates the transform after a step with the innovations `E` of the walkers
# and their proposed positions, as the columns of matrices:
_tune_device_transform!!(
    f_transform, tuner_state::Union{NoMCMCTransformTuningState,FrozenMCMCTransformTunerState},
    ::MCMCProposalState, ::AbstractMatrix, ::AbstractMatrix, ::AbstractVector
) = f_transform, tuner_state

# The same update as the RAM tuning of chains on the host, always with a full
# Cholesky decomposition. Walkers with infinite innovations are ignored, like
# walkers that don't move:
function _tune_device_transform!!(
    f_transform::MulAdd{<:LowerTriangular}, tuner_state::RAMTrafoTunerState,
    proposal::MCMCProposalState, E::AbstractMatrix{T}, X_proposed::AbstractMatrix{T}, p_accept::AbstractVector{<:Real}
) where {T<:Real}
    L, b = parent(f_transform.A), f_transform.b
    n_dims, n_walkers = size(E)
    η = min(1, n_dims * tuner_state.nsteps^(-tuner_state.tuning.gamma))
    rate, target_acceptance = T(η / n_walkers), T(get_target_acceptance_ratio(proposal))

    p = T.(p_accept)'
    norm_E = sqrt.(sum(abs2, E; dims = 1))
    usable = (norm_E .> 0) .& isfinite.(norm_E)
    # With unit vectors the weights stay bounded, however small the
    # innovations are:
    V = L * ifelse.(usable, E ./ norm_E, zero(T))
    weights = ifelse.(usable, rate .* (p .- target_acceptance), zero(T))
    C = cholesky(Hermitian(L * L' .+ (V .* weights) * V', :L); check = false)
    # The decomposition leaves undefined values above the diagonal:
    L_new = _is_valid_factorization(C) ? tril!(parent(C.L)) : L

    mean_update = sum(ifelse.(p .> 0, (X_proposed .- b) .* p, zero(T)); dims = 2)
    b_new = b .+ (rate / 10) .* vec(mean_update)

    return MulAdd(LowerTriangular(L_new), b_new), @set tuner_state.nsteps = tuner_state.nsteps + 1
end

_zero_if_invalid(logval::Real) = ifelse(_invalid_density_logval(logval), log_zero_density(typeof(logval)), logval)

# The transform of position differences:
_linear_part(::typeof(identity), E::AbstractMatrix{<:Real}) = E
_linear_part(f::MulAdd{<:LowerTriangular}, E::AbstractMatrix{<:Real}) = parent(f.A) * E



# Ends the current output block, whose first `nsteps` columns contain the last
# `nsteps` steps of the chain. Brings the sample ids of the chain state up to
# date along the way:
function _complete_output!(chain_state::_DeviceMCMCChainState, nsteps::Integer)
    (; output, stepno) = chain_state

    # The check that the steps left out. Invalid proposals are never accepted,
    # so the block contains all of them:
    V, logd = view(output.v, :, :, 1:output.ncols), vec(view(output.logd, :, 1:output.ncols))
    checked_logd = _check_density_logvals(mcmc_target(chain_state), nestedview(reshape(V, size(V, 1), :)), logd)
    checked_logd === logd || copyto!(logd, checked_logd)

    current_info, proposed_info = chain_state.current.x.info, chain_state.proposed.x.info
    proposal_idx = get_active_proposal_idx(chain_state.proposal)

    accepted = Array(view(output.accepted, :, 1:output.ncols))
    info = Matrix{MCMCSampleID}(undef, size(accepted))
    for j in 1:nsteps
        mask = view(accepted, :, j)
        proposed_info .= _step_sampleid.(current_info, stepno - nsteps + j, proposal_idx, mask)
        info[:, j] .= ifelse.(mask, current_info, proposed_info)
        current_info .= ifelse.(mask, proposed_info, current_info)
    end
    # Flushed samples are current samples:
    info[:, (nsteps + 1):end] .= current_info

    output.info = info
    return chain_state
end

function flush_samples!!(chain_state::_DeviceMCMCChainState)
    (; current, output) = chain_state

    nsteps = _is_complete(output) ? 0 : output.ncols
    _record_output!(output, true, current.x, current.x)
    _complete_output!(chain_state, nsteps)
    current.x.weight .= 0

    return chain_state
end

# Does nothing until an output block is complete:
function get_samples!(appendable, chain_state::_DeviceMCMCChainState, nonzero_weights::Bool)::typeof(appendable)
    (; output) = chain_state
    _is_complete(output) || return appendable

    (; ncols, info) = output
    v = Array(view(output.v, :, :, 1:ncols))
    logd, weight = Array(view(output.logd, :, 1:ncols)), Array(view(output.weight, :, 1:ncols))
    aux = chain_state.current.x.aux
    for idx in CartesianIndices(weight)
        if !nonzero_weights || weight[idx] > 0
            i = idx[1]
            checked_push!(appendable[i], DensitySample(view(v, :, idx), logd[idx], weight[idx], info[idx], aux[i]))
        end
    end

    _clear_output!(output)
    return appendable
end

function finish_output!!(appendable, mcmc_state::MCMCState{<:_DeviceMCMCChainState}, nonzero_weights::Bool)
    (; chain_state) = mcmc_state
    (; output) = chain_state
    output.ncols > 0 && !_is_complete(output) && _complete_output!(chain_state, output.ncols)
    # Output that is not wanted must not reach the output of a later iteration:
    isnothing(appendable) ? _clear_output!(output) : get_samples!(appendable, chain_state, nonzero_weights)
    return nothing
end


# The z-side of the chain state, computed on request with one solve per batch:
function mcmc_update_z_position!!(chain_state::_DeviceMCMCChainState)
    (; f_transform, current, proposed) = chain_state
    ladj = _transform_ladj(f_transform)
    for (; x, z) in (current, proposed)
        flatview(z.v) .= _inverse_transform(f_transform, flatview(x.v))
        z.logd .= x.logd .+ ladj
        z.weight .= x.weight
        z.info .= x.info
        z.aux .= x.aux
    end
    return chain_state
end

# `ldiv!` with a separate output, `A \ B` indexes element by element if the
# triangular matrix `A` happens to be diagonal:
_inverse_transform(::typeof(identity), X::AbstractMatrix{<:Real}) = X
_inverse_transform(f::MulAdd{<:LowerTriangular}, X::AbstractMatrix{<:Real}) = ldiv!(similar(X), f.A, X .- f.b)

current_sample_z(chain_state::_DeviceMCMCChainState) = mcmc_update_z_position!!(chain_state).current.z
proposed_sample_z(chain_state::_DeviceMCMCChainState) = mcmc_update_z_position!!(chain_state).proposed.z
