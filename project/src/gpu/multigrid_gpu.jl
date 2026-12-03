# M2.4.5: Preallocated recursive CUDA V-cycle
# Include the GPU smoother, residual, restriction, prolongation,
# and workspace files before this file.
using CUDA

function correction_kernel!(u, ef, N)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    if i <= N && j <= N
        @inbounds u[i+1,j+1] += ef[i,j]
    end
    return nothing
end

function correct_solution_gpu!(u, ef; threads=(32, 8))
    N = size(ef, 1)
    @assert size(ef) == (N, N)
    @assert size(u) == (N+2, N+2)
    blocks = (cld(N, threads[1]), cld(N, threads[2]))
    @cuda threads=threads blocks=blocks correction_kernel!(u, ef, N)
    return u
end

function coarse_solve_kernel!(u, f, h2_over_4)
    # Match the CPU V-cycle: homogeneous Dirichlet error boundaries.
    @inbounds u[2,2] = h2_over_4 * f[1,1]
    return nothing
end

function solve_coarse_gpu!(u, f, h)
    @assert size(f) == (1, 1)
    @assert size(u) == (3, 3)
    @cuda threads=1 blocks=1 coarse_solve_kernel!(u, f, h^2 / 4)
    return u
end

function vcycle_workspace_gpu!(u::CuArray{Float64,2},
                               f::CuArray{Float64,2}, h,
                               workspace::MGWorkspaceGPU;
                               nu1=2, nu2=2, threads=(32, 8))
    N = workspace.N
    @assert size(f) == (N, N)
    @assert size(u) == (N+2, N+2)
    @assert nu1 isa Integer && nu1 >= 0
    @assert nu2 isa Integer && nu2 >= 0
    @assert length(threads) == 2 && all(t -> t isa Integer && t > 0, threads)
    return _vcycle_workspace_gpu!(u, f, h, workspace, 1, nu1, nu2, threads)
end

function _vcycle_workspace_gpu!(u, f, h, workspace, depth,
                                nu1, nu2, threads)
    N = size(f, 1)
    if N == 1
        return solve_coarse_gpu!(u, f, h)
    end

    level = workspace.levels[depth]

    # 1. Pre-smoothing
    for k in 1:nu1
        redblack_step_gpu!(u, f, h; threads=threads)
    end

    # 2. Fine-grid residual
    compute_residual_gpu!(level.r, u, f, h; threads=threads)

    # 3. Restriction
    restrict_full_weighting_gpu!(level.rc, level.r; threads=threads)

    # 4. Coarse-grid error equation (reset on every cycle)
    fill!(level.ec, 0.0)
    _vcycle_workspace_gpu!(level.ec, level.rc, 2*h, workspace,
                          depth+1, nu1, nu2, threads)

    # 5. Prolongation
    prolong_bilinear_gpu!(level.ef, level.ec; threads=threads)

    # 6. Fine-grid correction (interior only)
    correct_solution_gpu!(u, level.ef; threads=threads)

    # 7. Post-smoothing
    for k in 1:nu2
        redblack_step_gpu!(u, f, h; threads=threads)
    end

    return u
end
