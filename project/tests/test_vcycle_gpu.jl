# M2.4.5: Numerical verification of the GPU V-cycle
using CUDA
using Test
using Random
using LinearAlgebra

include("../src/cpu/operator.jl")
include("../src/cpu/residual.jl")
include("../src/cpu/redblack.jl")
include("../src/cpu/multigrid.jl")
include("../src/cpu/residual_inplace.jl")
include("../src/cpu/restriction_inplace.jl")
include("../src/cpu/prolongation_inplace.jl")
include("../src/cpu/multigrid_workspace.jl")
include("../src/cpu/multigrid_inplace.jl")

include("../src/gpu/redblack_gpu.jl")
include("../src/gpu/residual_gpu.jl")
include("../src/gpu/restriction_gpu.jl")
include("../src/gpu/prolongation_gpu.jl")
include("../src/gpu/multigrid_workspace_gpu.jl")
include("../src/gpu/multigrid_gpu.jl")

CUDA.allowscalar(false)
Random.seed!(42)

const RTOL = 1e-10
const ATOL = 1e-12

function relative_residual_gpu(u, f, h, r)
    compute_residual_gpu!(r, u, f, h)
    return norm(r) / norm(f)
end

@testset "CUDA Multigrid V-cycle" begin
    @testset "Workspace hierarchy" begin
        for N in (1, 3, 7, 63, 511)
            ws = MGWorkspaceGPU(N)
            @test ws.N == N
            @test length(ws.levels) == trailing_zeros(N+1) - 1
            n = N
            for level in ws.levels
                nc = (n-1) ÷ 2
                @test all(a -> a isa CuArray, (level.r, level.rc, level.ec, level.ef))
                @test size(level.r) == (n, n)
                @test size(level.rc) == (nc, nc)
                @test size(level.ec) == (nc+2, nc+2)
                @test size(level.ef) == (n, n)
                n = nc
            end
        end
        @test_throws AssertionError MGWorkspaceGPU(0)
        @test_throws AssertionError MGWorkspaceGPU(5)
    end

    @testset "Coarsest grid" begin
        f = fill(8.0, 1, 1)
        u = CUDA.zeros(Float64, 3, 3)
        fg = CuArray(f)
        @test solve_coarse_gpu!(u, fg, 0.5) === u
        expected = zeros(3, 3)
        expected[2,2] = 0.5
        @test Array(u) == expected
        @test Array(fg) == f
    end

    @testset "Fine-grid correction" begin
        for N in (3, 63, 127)
            u = randn(N+2, N+2)
            ef = randn(N, N)
            ug, efg = CuArray(u), CuArray(ef)
            expected = copy(u)
            expected[2:N+1,2:N+1] .+= ef
            @test correct_solution_gpu!(ug, efg) === ug
            @test Array(ug) == expected
            @test Array(efg) == ef
        end
    end

    @testset "CPU/GPU agreement and workspace reuse" begin
        for N in (1, 3, 7, 31, 63, 255, 511, 1023, 2047)
            h = 1.0 / (N+1)
            f = rand(N, N)
            u_cpu = zeros(Float64, N+2, N+2)
            u_gpu, f_gpu = CuArray(u_cpu), CuArray(f)
            cpu_ws, gpu_ws = MGWorkspace(N), MGWorkspaceGPU(N)
            r_gpu = CuArray{Float64}(undef, N, N)

            for cycle in 1:5
                vcycle_workspace!(u_cpu, f, h, cpu_ws)
                @test vcycle_workspace_gpu!(u_gpu, f_gpu, h, gpu_ws) === u_gpu
                result = Array(u_gpu)
                @test isapprox(result, u_cpu; rtol=RTOL, atol=ATOL)
                @test all(isfinite, result)
                @test all(iszero, result[1,:]) && all(iszero, result[end,:]) &&
                      all(iszero, result[:,1]) && all(iszero, result[:,end])
            end

            rr_cpu = relative_residual(u_cpu, f, h)
            rr_gpu = relative_residual_gpu(u_gpu, f_gpu, h, r_gpu)
            # Residual computation magnifies roundoff by h^-2 at large N.
            @test isapprox(rr_gpu, rr_cpu; rtol=1e-7, atol=1e-9)
            @test Array(f_gpu) == f
            println("N = $N, max solution error = ", maximum(abs, Array(u_gpu) - u_cpu),
                    ", CPU/GPU relative residual = ", rr_cpu, " / ", rr_gpu)
        end
    end

    @testset "Nonzero initial iterate and launch configurations" begin
        N = 63
        h = 1.0 / (N+1)
        f = randn(N, N)
        initial = zeros(N+2, N+2)
        initial[2:N+1,2:N+1] .= 0.01 .* randn(N, N)
        for threads in ((8,8), (32,8), (64,4), (32,16))
            u_cpu = copy(initial)
            u_gpu, f_gpu = CuArray(initial), CuArray(f)
            cpu_ws, gpu_ws = MGWorkspace(N), MGWorkspaceGPU(N)
            vcycle_workspace!(u_cpu, f, h, cpu_ws; nu1=1, nu2=3)
            vcycle_workspace_gpu!(u_gpu, f_gpu, h, gpu_ws;
                                  nu1=1, nu2=3, threads=threads)
            @test isapprox(Array(u_gpu), u_cpu; rtol=RTOL, atol=ATOL)
        end
    end

    @testset "Residual reduction" begin
        N = 63
        h = 1.0 / (N+1)
        u = CUDA.zeros(Float64, N+2, N+2)
        f = CUDA.ones(Float64, N, N)
        r = similar(f)
        ws = MGWorkspaceGPU(N)
        history = [relative_residual_gpu(u, f, h, r)]
        for cycle in 1:5
            vcycle_workspace_gpu!(u, f, h, ws)
            push!(history, relative_residual_gpu(u, f, h, r))
        end
        @test all(isfinite, history)
        @test history[end] < 0.01 * history[1]
        println("GPU relative residual history: ", history)
    end
end
