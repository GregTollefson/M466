# M2.4.5: GPU-resident multigrid workspace
using CUDA

struct MGLevelWorkspaceGPU{A<:CuArray{Float64,2}}
    r::A
    rc::A
    ec::A
    ef::A
end

struct MGWorkspaceGPU{A<:CuArray{Float64,2}}
    N::Int
    levels::Vector{MGLevelWorkspaceGPU{A}}
end

function MGWorkspaceGPU(N::Int)
    @assert N >= 1 && ispow2(N + 1)

    # Use the concrete array type selected by CUDA's default allocator.
    A = typeof(CUDA.zeros(Float64, 0, 0))
    levels = MGLevelWorkspaceGPU{A}[]
    n = N

    while n > 1
        nc = (n - 1) ÷ 2
        push!(levels, MGLevelWorkspaceGPU(
            CuArray{Float64}(undef, n, n),
            CuArray{Float64}(undef, nc, nc),
            CUDA.zeros(Float64, nc+2, nc+2),
            CuArray{Float64}(undef, n, n)
        ))
        n = nc
    end

    return MGWorkspaceGPU(N, levels)
end
