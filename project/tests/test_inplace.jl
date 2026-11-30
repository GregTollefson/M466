using Test
using Random
using LinearAlgebra

include("../src/cpu/operator.jl")
include("../src/cpu/residual.jl")
include("../src/cpu/operator_inplace.jl")
include("../src/cpu/residual_inplace.jl")
include("../src/cpu/multigrid.jl")
include("../src/cpu/restriction_inplace.jl")
include("../src/cpu/prolongation_inplace.jl")

Random.seed!(42)

@testset "In-place multigrid components" begin

    for N in (1, 3, 63, 255, 1023)

        h = 1.0 / (N + 1)

        u = zeros(Float64, N+2, N+2)
        u[2:N+1, 2:N+1] .= rand(N, N)

        f = rand(N, N)

        # Preallocate output arrays
        Au = zeros(Float64, N, N)
        r = zeros(Float64, N, N)

        # Reference implementation
        Au_ref = apply_operator(u, h)
        r_ref = compute_residual(u, f, h)

        # In-place implementation
        apply_operator!(Au, u, h)
        compute_residual!(r, u, f, h)

        # Numerical agreement
        @test Au ≈ Au_ref
        @test r ≈ r_ref

        # Memory allocation
        alloc_operator = @allocated apply_operator!(Au, u, h)
        alloc_residual = @allocated compute_residual!(r, u, f, h)

        @test alloc_operator == 0
        @test alloc_residual == 0

        println(
            "N = $N",
            " | Operator allocation: $alloc_operator bytes",
            " | Residual allocation: $alloc_residual bytes"
        )
    end
end

@testset "In-place restriction" begin

    for N in (3, 7, 63, 255, 1023, 2047)

        Nc = (N - 1) ÷ 2

        r = rand(N, N)
        rc = zeros(Float64, Nc, Nc)

        # Reference implementation
        rc_ref = restrict_full_weighting(r)

        # In-place implementation
        restrict_full_weighting!(rc, r)

        # Numerical agreement
        @test rc == rc_ref

        # Memory allocation
        alloc = @allocated restrict_full_weighting!(rc, r)

        @test alloc == 0

        println(
            "N = $N",
            " | Restriction allocation: $alloc bytes"
        )
    end
end

@testset "In-place prolongation" begin

    for Nc in (1, 3, 31, 127, 511, 1023)

        Nf = 2*Nc + 1

        # Coarse-grid correction with zero boundaries
        ec = zeros(Float64, Nc+2, Nc+2)
        ec[2:Nc+1, 2:Nc+1] .= rand(Nc, Nc)

        # Preallocated fine-grid correction
        ef = zeros(Float64, Nf, Nf)

        # Reference implementation
        ef_ref = prolong_bilinear(
            ec[2:Nc+1, 2:Nc+1]
        )

        # In-place implementation
        prolong_bilinear!(ef, ec)

        # Numerical agreement
        @test ef == ef_ref

        # Verify that existing workspace values are overwritten
        fill!(ef, NaN)
        prolong_bilinear!(ef, ec)

        @test ef == ef_ref

        # Memory allocation
        alloc = @allocated prolong_bilinear!(ef, ec)

        @test alloc == 0

        println(
            "Nf = $Nf",
            " | Prolongation allocation: $alloc bytes"
        )
    end
end