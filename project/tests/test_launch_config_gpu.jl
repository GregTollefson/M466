
# test_launch_config_gpu.jl
# M2.4.4: Validate alternative CUDA launch configurations

using CUDA
using Test
using Random

include("../src/cpu/operator_inplace.jl")
include("../src/cpu/redblack.jl")
include("../src/cpu/residual_inplace.jl")
include("../src/cpu/restriction_inplace.jl")
include("../src/cpu/prolongation_inplace.jl")

include("../src/gpu/operator_gpu.jl")
include("../src/gpu/redblack_gpu.jl")
include("../src/gpu/residual_gpu.jl")
include("../src/gpu/restriction_gpu.jl")
include("../src/gpu/prolongation_gpu.jl")

CUDA.allowscalar(false)

Random.seed!(1234)

const BLOCK_CONFIGS = (
    (8, 8),
    (16, 8),
    (32, 4),
    (16, 16),
    (32, 8),
    (64, 4),
    (32, 16)
)

const GRID_SIZES = (3, 31, 63, 127, 511)

const RTOL = 1e-12
const ATOL = 1e-12


# ============================================================
# Validate one grid and launch configuration
# ============================================================

function validate_config(N, threads)

    h = 1.0 / (N + 1)
    Nc = (N - 1) ÷ 2

    # Common inputs, including nonzero boundary values
    u = randn(Float64, N+2, N+2)
    f = randn(Float64, N, N)
    ec = randn(Float64, Nc+2, Nc+2)

    ug = CuArray(u)
    fg = CuArray(f)
    ecg = CuArray(ec)

    # --------------------------------------------------------
    # 1. Poisson operator
    # --------------------------------------------------------

    @testset "Operator" begin

        Au = zeros(Float64, N, N)
        Aug = CUDA.fill(NaN, N, N)

        apply_operator!(Au, u, h)

        CUDA.@sync apply_operator_gpu!(
            Aug, ug, h; threads=threads
        )

        result = Array(Aug)

        @test isapprox(result, Au; rtol=RTOL, atol=ATOL)
        @test all(isfinite, result)
        @test Array(ug) == u

    end

    # --------------------------------------------------------
    # 2. Red-black Gauss-Seidel
    # --------------------------------------------------------

    @testset "Red-black" begin

        u_cpu = copy(u)
        u_gpu = CuArray(u)

        redblack_step!(u_cpu, f, h)

        CUDA.@sync redblack_step_gpu!(
            u_gpu, fg, h; threads=threads
        )

        result = Array(u_gpu)

        @test isapprox(result, u_cpu; rtol=RTOL, atol=ATOL)
        @test all(isfinite, result)
        @test Array(fg) == f

        # Boundary preservation
        @test result[1, :] == u[1, :]
        @test result[end, :] == u[end, :]
        @test result[:, 1] == u[:, 1]
        @test result[:, end] == u[:, end]

    end

    # --------------------------------------------------------
    # 3. Fused residual
    # --------------------------------------------------------

    @testset "Residual" begin

        r = zeros(Float64, N, N)
        rg = CUDA.fill(NaN, N, N)

        compute_residual!(r, u, f, h)

        CUDA.@sync compute_residual_gpu!(
            rg, ug, fg, h; threads=threads
        )

        result = Array(rg)

        @test isapprox(result, r; rtol=RTOL, atol=ATOL)
        @test all(isfinite, result)
        @test Array(ug) == u
        @test Array(fg) == f

    end

    # --------------------------------------------------------
    # 4. Full-weighting restriction
    # --------------------------------------------------------

    @testset "Restriction" begin

        r = randn(Float64, N, N)
        rg = CuArray(r)

        rc = zeros(Float64, Nc, Nc)
        rcg = CUDA.fill(NaN, Nc, Nc)

        restrict_full_weighting!(rc, r)

        CUDA.@sync restrict_full_weighting_gpu!(
            rcg, rg; threads=threads
        )

        result = Array(rcg)

        @test isapprox(result, rc; rtol=RTOL, atol=ATOL)
        @test all(isfinite, result)
        @test Array(rg) == r
        @test size(result) == (Nc, Nc)

    end

    # --------------------------------------------------------
    # 5. Bilinear prolongation
    # --------------------------------------------------------

    @testset "Prolongation" begin

        ef = zeros(Float64, N, N)
        efg = CUDA.fill(NaN, N, N)

        prolong_bilinear!(ef, ec)

        CUDA.@sync prolong_bilinear_gpu!(
            efg, ecg; threads=threads
        )

        result = Array(efg)

        @test isapprox(result, ef; rtol=RTOL, atol=ATOL)
        @test all(isfinite, result)
        @test Array(ecg) == ec
        @test size(result) == (N, N)

    end

    return nothing

end


# ============================================================
# Main test suite
# ============================================================

@testset "CUDA Launch Configurations" begin

    for threads in BLOCK_CONFIGS

        println("\nTesting CUDA block: ", threads)

        @testset "Block $threads" begin

            for N in GRID_SIZES

                @testset "N = $N" begin

                    validate_config(N, threads)

                    println("  N = ", N, " passed")

                end

            end

        end

    end

end
