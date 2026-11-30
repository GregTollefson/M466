# multigrid_inplace.jl
# Phase 2: Preallocated recursive multigrid V-cycle

function vcycle_workspace!(u, f, h, workspace::MGWorkspace;
                           nu1=2,
                           nu2=2,
                           smoother=redblack_step!)

    @assert size(f) == (workspace.N, workspace.N)
    @assert size(u) == (workspace.N+2, workspace.N+2)

    return _vcycle_workspace!(
        u, f, h, workspace, 1, nu1, nu2, smoother
    )
end


function _vcycle_workspace!(u, f, h, workspace,
                            depth, nu1, nu2,
                            smoother::F) where {F}

    N = size(f, 1)

    # Coarsest grid: direct solution
    if N == 1
        u[2,2] = (h^2 / 4) * f[1,1]
        return u
    end

    # Retrieve preallocated workspace for this level
    level = workspace.levels[depth]

    # 1. Pre-smoothing
    for k in 1:nu1
        smoother(u, f, h)
    end

    # 2. Compute fine-grid residual
    compute_residual!(level.r, u, f, h)

    # 3. Restrict residual to coarse grid
    restrict_full_weighting!(level.rc, level.r)

    # 4. Solve coarse-grid error equation
    fill!(level.ec, 0.0)

    _vcycle_workspace!(
        level.ec, level.rc, 2*h,
        workspace, depth+1,
        nu1, nu2, smoother
    )

    # 5. Prolongate correction
    prolong_bilinear!(level.ef, level.ec)

    # 6. Correct fine-grid approximation
    @inbounds for j in 1:N
        for i in 1:N
            u[i+1,j+1] += level.ef[i,j]
        end
    end

    # 7. Post-smoothing
    for k in 1:nu2
        smoother(u, f, h)
    end

    return u
end