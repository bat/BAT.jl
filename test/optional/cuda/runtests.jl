# This file is a part of BAT.jl, licensed under the MIT License (MIT).

import Test

# These tests need a CUDA GPU, so they have an environment of their own and
# are not part of the CI runs.
Test.@testset "BAT with CUDA" begin
    include("test_cuda.jl")
end
