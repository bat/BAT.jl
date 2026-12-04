# This file is a part of BAT.jl, licensed under the MIT License (MIT).

module BATDistributionsADExt

import BAT
import DistributionsAD
using DistributionsAD: TuringDirichlet

# Besides explicit use, `TuringDirichlet` arises from DistributionsAD's Zygote
# adjoint for the `Dirichlet` constructor, e.g. in hierarchical priors.

BAT.eff_totalndof(d::TuringDirichlet) = length(d) - 1

BAT.std_dist_to(trg_d::TuringDirichlet) = BAT.StandardMvUniform(BAT.eff_totalndof(trg_d))
BAT.std_dist_from(trg_d::TuringDirichlet) = BAT.StandardMvUniform(BAT.eff_totalndof(trg_d))

BAT.dist_trafo_impl(trg_d::TuringDirichlet, src_d::BAT.StandardMvUniform, src_v::AbstractVector{<:Real}) =
    BAT._dirichlet_from_stdmvuniform(trg_d.alpha, src_d, src_v)

BAT.dist_trafo_impl(trg_d::BAT.StandardMvUniform, src_d::TuringDirichlet, src_v::AbstractVector{<:Real}) =
    BAT._dirichlet_to_stdmvuniform(src_d.alpha, trg_d, src_v)

end # module BATDistributionsADExt
