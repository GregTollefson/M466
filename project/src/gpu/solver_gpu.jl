# M2.4.6: GPU-resident multigrid solve to convergence.
# Include multigrid_workspace_gpu.jl and multigrid_gpu.jl first,
# together with the component kernels required by the V-cycle.
using CUDA
using LinearAlgebra

"""
    solve_multigrid_gpu!(u, f, h, workspace; tol=1e-8,
                         maxcycles=50, nu1=2, nu2=2,
                         threads=(32,8), residual=nothing)

Solve the homogeneous Dirichlet Poisson problem in place. All grid arrays
stay on the device. The residual norm is returned to the host once per
check. For zero RHS use the absolute residual norm instead of a ratio.
Return `(cycles, residual, converged)` as a named tuple. Nonfinite residuals
terminate with `converged=false`. Optionally supply a separate preallocated
GPU residual buffer (required for allocation-free repeated N=1 solves).
"""
function solve_multigrid_gpu!(u::CuArray{Float64,2},
                              f::CuArray{Float64,2}, h,
                              workspace::MGWorkspaceGPU;
                              tol=1e-8, maxcycles=50,
                              nu1=2, nu2=2, threads=(32,8),
                              residual=nothing)
    N = workspace.N
    @assert size(f) == (N,N)
    @assert size(u) == (N+2,N+2)
    @assert isfinite(h) && h > 0
    @assert isfinite(tol) && tol > 0
    @assert maxcycles isa Integer && maxcycles >= 0
    @assert nu1 isa Integer && nu1 >= 0
    @assert nu2 isa Integer && nu2 >= 0
    @assert length(threads) == 2 && all(t -> t isa Integer && t > 0, threads)
    r = if residual !== nothing
        residual
    elseif N == 1
        similar(f)
    else
        workspace.levels[1].r
    end
    @assert r isa CuArray{Float64,2} && size(r) == (N,N)
    @assert !Base.mightalias(r, f) && !Base.mightalias(r, u)
    # The V-cycle may overwrite r when it is the finest workspace residual.
    # Recompute it after every cycle before evaluating the stopping test.
    fnorm = norm(f)
    scale = iszero(fnorm) ? 1.0 : fnorm
    compute_residual_gpu!(r, u, f, h; threads=threads)
    rho = norm(r) / scale
    cycles = 0
    while isfinite(rho) && rho >= tol && cycles < maxcycles
        vcycle_workspace_gpu!(u, f, h, workspace;
                              nu1=nu1, nu2=nu2, threads=threads)
        cycles += 1
        compute_residual_gpu!(r, u, f, h; threads=threads)
        rho = norm(r) / scale
    end
    return (cycles=cycles, residual=rho,
            converged=isfinite(fnorm) && isfinite(rho) && rho < tol)
end
