using CUDA

function vector_add_kernel!(c, a, b)

    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if i <= length(c)
        @inbounds c[i] = a[i] + b[i]
    end

    return nothing
end