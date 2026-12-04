# This file is a part of BAT.jl, licensed under the MIT License (MIT).

import Test

Test.@testset "BAT with DistributionsAD" begin
    include("test_distributionsad.jl")
end
