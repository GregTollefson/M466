# redblack_threaded.jl
# Multithreaded red-black Gauss-Seidel iteration

function redblack_step_static!(u, f, h)
    N = size(f, 1)

    # Red pass: even parity
    Threads.@threads :static for j in 2:N+1
        for i in 2:N+1
            if iseven(i + j)
                u[i,j] = (
                    u[i-1,j] + u[i+1,j] +
                    u[i,j-1] + u[i,j+1] +
                    h^2 * f[i-1,j-1]
                ) / 4
            end
        end
    end

    # Implicit synchronization barrier

    # Black pass: odd parity
    Threads.@threads :static for j in 2:N+1
        for i in 2:N+1
            if isodd(i + j)
                u[i,j] = (
                    u[i-1,j] + u[i+1,j] +
                    u[i,j-1] + u[i,j+1] +
                    h^2 * f[i-1,j-1]
                ) / 4
            end
        end
    end

    return u
end