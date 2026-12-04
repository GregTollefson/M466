using Printf
using LinearAlgebra
using Plots

# Integrand
f(x) = 1 / (1 + (x - 1)^2)

# Midpoint rule for a single subinterval
function quadmp(alpha, beta)
    m = (alpha + beta) / 2
    return (beta - alpha) * f(m)
end

# Composite midpoint rule
function compmp(a, b, n)
    h = (b - a) / n
    xn = [a + h*j for j = 0:n]

    return sum(quadmp(xn[j], xn[j+1]) for j = 1:n)
end

function midpoint_error(n)

    setprecision(BigFloat, 128) do

        a = BigFloat(-1)
        b = BigFloat(1)

        exact = atan(BigFloat(2))
        Mn = compmp(a, b, n)

        return abs(Mn - exact)
    end
end

function problem1_i()

    a = -1.0
    b = 1.0

    exact = atan(2.0)

    n_values = [2^m for m = 2:12]
    M_values = Float64[]
    E_values = Float64[]

    println("Problem 1(i): Composite Midpoint Rule")
    @printf("Exact integral: %.15f\n\n", exact)

    @printf("%8s %22s %18s\n", "n", "Mn", "En")
    println("-"^50)

    for n in n_values

        Mn = compmp(a, b, n)
        En = abs(Mn - exact)

        push!(M_values, Mn)
        push!(E_values, En)

        @printf("%8d %22.15f %18.10e\n", n, Mn, En)
    end

    return n_values, M_values, E_values
end

function problem1_ii(n_values, E_values)

    x = log2.(n_values)
    y = log2.(E_values)

    p = plot(
        x, y,
        marker = :circle,
        linewidth = 2,
        xlabel = "log2(n)",
        ylabel = "log2(En)",
        title = "Composite Midpoint Rule Convergence",
        label = "Midpoint error",
        legend = :topright,
        grid = true
    )

    display(p)

    savefig(p, "midpoint_convergence.png")

    return p
end

function problem1_iii(n_values, E_values)

    x = log2.(n_values)

    # Construct Vandermonde matrix
    V = hcat(ones(length(x)), x)

    # Construct data vector
    Y = log2.(E_values)

    # Least squares solution
    w = V \ Y

    println("\nProblem 1(iii): Least Squares Fit")

    println("\nVandermonde matrix:")
    display(V)

    println("\nData vector:")
    display(Y)

    @printf("\nw1 = %.12f\n", w[1])
    @printf("w2 = %.12f\n", w[2])

    @printf("Expected slope: -2.0\n")
    @printf("Slope error: %.10e\n", abs(w[2] + 2))

    return w
end

function problem1_iv(w)

    tol = 1e-13

    w1 = w[1]
    w2 = w[2]

    # Predicted number of subintervals
    n_real = 2^((log2(tol) - w1) / w2)

    # Round up to the nearest integer
    n_pred = ceil(Int, n_real)

    # Predicted error
    E_pred = 2^(w1 + w2*log2(n_pred))

    println("\nProblem 1(iv): Error Prediction")

    @printf("Target error:        %.10e\n", tol)
    @printf("Predicted n (real):  %.6f\n", n_real)
    @printf("Predicted n (int):   %d\n", n_pred)
    @printf("Predicted error:     %.10e\n", E_pred)

    return n_pred
end

function problem1_v(n_pred)

    a = -1.0
    b = 1.0

    tol = 1e-13
    exact = atan(2.0)

    Mn = compmp(a, b, n_pred)
    En = abs(Mn - exact)

    println("\nProblem 1(v): Verify Prediction")

    @printf("Number of subintervals: %d\n", n_pred)
    @printf("Exact integral:         %.16f\n", exact)
    @printf("Midpoint approximation: %.16f\n", Mn)
    @printf("Actual error:           %.10e\n", En)
    @printf("Target error:           %.10e\n", tol)
    @printf("Error/tolerance ratio:  %.10f\n", En/tol)

    if En <= tol
        println("Target accuracy achieved.")
    else
        println("Target accuracy NOT achieved.")
    end

    return En
end

function problem1_vi(n_pred)

    tol = 1e-13

    n_low = n_pred
    n_high = 2*n_pred

    # Ensure lower bound fails tolerance
    while midpoint_error(n_low) <= tol
        n_low = max(1, div(n_low, 2))
    end

    # Ensure upper bound satisfies tolerance
    while midpoint_error(n_high) > tol
        n_high = 2*n_high
    end

    println("\nProblem 1(vi): Integer Bisection w/BigFloat")

    @printf("Initial lower bound: %d\n", n_low)
    @printf("Initial upper bound: %d\n\n", n_high)

    @printf("%5s %12s %12s %12s %18s\n",
            "Iter", "n_low", "n_mid", "n_high", "Error")

    println("-"^65)

    iter = 0

    while n_high - n_low > 1

        iter += 1

        n_mid = div(n_low + n_high, 2)
        En = midpoint_error(n_mid)

        @printf("%5d %12d %12d %12d %18.10e\n",
                iter, n_low, n_mid, n_high, En)

        if En <= tol
            n_high = n_mid
        else
            n_low = n_mid
        end
    end

    n_min = n_high

    println("\nBisection Results")

    @printf("Iterations:       %d\n", iter)
    @printf("Computed n:       %d\n", n_min)
    @printf("Error at n:       %.10e\n",
            midpoint_error(n_min))
    @printf("Error at n-1:     %.10e\n",
            midpoint_error(n_min - 1))

    return n_min
end

function gauss_legendre(n)

    # Main diagonal
    d = zeros(n)

    # Off-diagonal entries
    beta = [k / sqrt(4*k^2 - 1) for k = 1:n-1]

    # Construct symmetric tridiagonal Jacobi matrix
    J = SymTridiagonal(d, beta)

    # Eigendecomposition
    F = eigen(J)

    # Quadrature nodes
    nodes = F.values

    # Quadrature weights
    weights = 2 .* F.vectors[1, :].^2

    return nodes, weights
end

function gauss_quad(n)

    nodes, weights = gauss_legendre(n)

    return sum(weights .* f.(nodes))
end
function problem1_vii(n_min)

    tol = 1e-13
    exact = atan(2.0)

    println("\nProblem 1(vii): Gauss-Legendre Quadrature")

    @printf("%6s %22s %18s\n", "n", "Gn", "En")
    println("-"^50)

    for n = 1:100

        Gn = gauss_quad(n)
        En = abs(Gn - exact)

        @printf("%6d %22.15f %18.10e\n", n, Gn, En)

        if En <= tol

            println("\nQuadrature Comparison")

            @printf("Target error:         %.10e\n", tol)
            @printf("Midpoint nodes:       %d\n", n_min)
            @printf("Gauss-Legendre nodes: %d\n", n)
            @printf("Gauss-Legendre error: %.10e\n", En)
            @printf("Node reduction factor: %.2f\n", n_min/n)

            return n
        end
    end

    error("Target tolerance not achieved.")
end

# Problem 1(i)
n_values, M_values, E_values = problem1_i()

# Problem 1(ii)
println("\nProblem 1(ii): Plotting log-log convergence")
println("Plot saved as 'midpoint_convergence.png'")
problem1_ii(n_values, E_values)

# Problem 1(iii)
w = problem1_iii(n_values, E_values)

# Problem 1(iv)
n_pred = problem1_iv(w)

# Problem 1(v)
E_actual = problem1_v(n_pred)

# Problem 1(vi)
n_min = problem1_vi(n_pred)

# Problem 1(vii)
n_gauss = problem1_vii(n_min)