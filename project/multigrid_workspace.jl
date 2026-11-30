# multigrid_workspace.jl
# Phase 2: Preallocated multigrid workspace

struct MGLevelWorkspace
    r::Matrix{Float64}
    rc::Matrix{Float64}
    ec::Matrix{Float64}
    ef::Matrix{Float64}
end


struct MGWorkspace
    N::Int
    levels::Vector{MGLevelWorkspace}
end


function MGWorkspace(N::Int)

    # Require N = 2^k - 1
    @assert N >= 1
    @assert ispow2(N + 1)

    levels = MGLevelWorkspace[]

    n = N

    while n > 1

        nc = (n - 1) ÷ 2

        level = MGLevelWorkspace(
            Matrix{Float64}(undef, n, n),
            Matrix{Float64}(undef, nc, nc),
            zeros(Float64, nc+2, nc+2),
            Matrix{Float64}(undef, n, n)
        )

        push!(levels, level)

        n = nc

    end

    return MGWorkspace(N, levels)
end