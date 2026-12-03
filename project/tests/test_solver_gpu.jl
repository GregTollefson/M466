# M2.4.6: complete solve validation (run on CUDA-capable machine).
using CUDA, Test, LinearAlgebra, Random, SparseArrays
include("../src/cpu/operator.jl")
include("../src/cpu/residual.jl")
include("../src/cpu/redblack.jl")
include("../src/cpu/multigrid.jl")
include("../src/cpu/operator_inplace.jl")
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
include("../src/gpu/solver_gpu.jl")
CUDA.allowscalar(false)
Random.seed!(42)
const TOL = 1e-8

function cpu_solve!(u,f,h,ws)
    k=0
    rho=relative_residual(u,f,h)
    while rho >= TOL && k < 50
        vcycle_workspace!(u,f,h,ws)
        k+=1
        rho=relative_residual(u,f,h)
    end
    return k,rho
end

@testset "Complete CUDA multigrid solver" begin
    @testset "Constant RHS, N=$N" for N in (1,3,7,15,31,63,127,255,511,1023,2047)
        h=1.0/(N+1)
        f=ones(Float64,N,N)
        u=zeros(Float64,N+2,N+2)
        ug=CuArray(u); fg=CuArray(f)
        ws=MGWorkspaceGPU(N)
        k,rho=cpu_solve!(u,f,h,MGWorkspace(N))
        s=solve_multigrid_gpu!(ug,fg,h,ws)
        got=Array(ug)
        @test s.converged
        @test s.cycles <= 50
        @test rho < TOL
        @test s.cycles == k
        @test isapprox(s.residual,rho; atol=1e-10,rtol=1e-3)
        @test isapprox(got,u;atol=1e-12,rtol=1e-10)
        @test relative_residual(got,f,h) < TOL
        @test Array(fg)==f
        @test all(iszero,got[1,:]) && all(iszero,got[end,:])
        @test all(iszero,got[:,1]) && all(iszero,got[:,end])
        # Already converged and then workspace reuse from zero.
        s2=solve_multigrid_gpu!(ug,fg,h,ws)
        @test s2.converged && s2.cycles==0
        fill!(ug,0.0)
        s3=solve_multigrid_gpu!(ug,fg,h,ws)
        @test s3.converged && s3.cycles==s.cycles
        @test isapprox(Array(ug),got;atol=1e-12,rtol=1e-10)
        println("N=$N cycles=$(s.cycles) residual=$(s.residual)")
    end
    @testset "Independent sparse direct reference" begin
        N=15; h=1.0/(N+1)
        f=randn(N,N); ug=CUDA.zeros(Float64,N+2,N+2)
        e=ones(N)
        T=spdiagm(-1=>-e[1:end-1],0=>2*e,1=>-e[1:end-1])
        I_N=sparse(1.0I,N,N)
        A=(kron(I_N,T)+kron(T,I_N))/h^2
        direct=A\vec(f)
        s=solve_multigrid_gpu!(ug,CuArray(f),h,MGWorkspaceGPU(N))
        interior=vec(Array(ug)[2:N+1,2:N+1])
        @test s.converged
        @test norm(interior-direct)/norm(direct)<1e-7
        @test norm(A*interior-vec(f))/norm(f)<TOL
    end
    @testset "Manufactured discrete solution, N=$N" for N in (7,63,255)
        h=1.0/(N+1)
        exact=zeros(N+2,N+2)
        for j in 1:N,i in 1:N
            exact[i+1,j+1]=sinpi(i*h)*sinpi(j*h)
        end
        f=apply_operator(exact,h)
        ug=CUDA.zeros(Float64,N+2,N+2)
        s=solve_multigrid_gpu!(ug,CuArray(f),h,MGWorkspaceGPU(N))
        @test s.converged
        @test norm(Array(ug)-exact)/norm(exact)<1e-7
        @test relative_residual(Array(ug),f,h)<TOL
    end
    @testset "Stopping conditions" begin
        N=7; h=1.0/(N+1); ws=MGWorkspaceGPU(N)
        ug=CUDA.zeros(Float64,N+2,N+2); fg=CUDA.ones(Float64,N,N)
        s=solve_multigrid_gpu!(ug,fg,h,ws;maxcycles=0)
        @test !s.converged && s.cycles==0 && s.residual≈1.0
        s=solve_multigrid_gpu!(ug,fg,h,ws;maxcycles=1)
        @test !s.converged && s.cycles==1 && s.residual<1
        fill!(ug,0.0); fill!(fg,0.0)
        s=solve_multigrid_gpu!(ug,fg,h,ws)
        @test s.converged && s.cycles==0 && s.residual==0.0
        u=zeros(N+2,N+2); u[2:end-1,2:end-1].=1.0
        copyto!(ug,u)
        s=solve_multigrid_gpu!(ug,fg,h,ws)
        @test s.converged && s.residual<TOL
        @test norm(apply_operator(Array(ug),h))<TOL
        fill!(fg,NaN)
        s=solve_multigrid_gpu!(ug,fg,h,ws)
        @test !s.converged && s.cycles==0
    end
end
