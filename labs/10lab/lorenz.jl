
using Plots

# Lorenz system
function f(y)
    r = [
        10 * (y[2] - y[1]),
        (28.0 - y[3]) * y[1] - y[2],
        y[1] * y[2] - (8/3) * y[3]
    ]

    return r
end

# Single RK2 timestep
function rk2(y, h)
    k1 = h * f(y)
    k2 = h * f(y + k1)

    return y + 0.5 * (k1 + k2)
end

# Advance n timesteps
function solve(y0, h, n)
    yn = copy(y0)  # prevents y0 from getting overwritten

    for j = 1:n
        yn = rk2(yn, h)
    end

    return yn
end

# Simulation parameters
N = 20480
T = 10
h = T / N

m = 16  # Skip m timesteps for each output to improve plotting speed
P = div(N, m) # Integer division to get the number of output points

# Allocate storage
X = zeros(P)
Y = zeros(P)
Z = zeros(P)

# Test initial condition
#y0 = [1.0, 2.0, 3.0]


# Initial condition from the link in the lab assignment 
y0 = [-4.26, 5.17, 35.38]
yj = copy(y0) # prevents y0 from getting overwritten

# Compute trajectory
for j = 1:P
    global yj = solve(yj, h, m)

    X[j] = yj[1]
    Y[j] = yj[2]
    Z[j] = yj[3]
end

# Plot trajectory
plt = plot(X, Y, Z,
    label = "Initial Condition: $y0",
    xlabel = "y1",
    ylabel = "y2",
    zlabel = "y3",
    title = "Lorenz System - RK2",
    linewidth = 1.0
)

display(plt)
savefig(plt, "butterfly.pdf")
