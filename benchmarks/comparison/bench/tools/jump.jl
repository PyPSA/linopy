using JuMP, HiGHS

const BUSES = 50

function basic_data(n)
    return (n = n, rhs = collect(0.0:n-1))
end

function knapsack_data(n)
    i = 0:n-1
    return (n = n, weight = Float64.(1 .+ (i .* 7919) .% 100),
            value = Float64.(1 .+ (i .* 104729 .+ 13) .% 100), capacity = 200.0)
end

function dispatch_data(T)
    B = BUSES; G = 4B; L = 2B; S = B
    t = 0:T-1
    hour = t .% 24
    solar = max.(sin.(pi .* (hour .- 6) ./ 12), 0.0)
    cf = ones(G, T)
    for g in 1:B
        cf[g, :] .= solar
        cf[B+g, :] .= 0.5 .+ 0.4 .* sin.(2pi .* t ./ 168 .+ (g - 1))
    end
    line_from = (0:L-1) .% B
    line_to = (line_from .+ [l < B ? 1 : 8 for l in 0:L-1]) .% B
    load = [30.0 * (1 + 0.3 * sin(2pi * (tt % 24) / 24 + b)) for b in 0:B-1, tt in 0:T-1]
    cost = vcat(fill(0.0, B), fill(0.0, B), fill(50.0, B), fill(30.0, B)) .+ 0.01 .* ((0:G-1) .% B)
    return (T = T, B = B, G = G, L = L, S = S, gen_bus = collect((0:G-1) .% B), pmax = 30.0 .* cf,
            cost = cost, line_from = collect(line_from), line_to = collect(line_to),
            storage_bus = collect(0:S-1), load = load)
end

new_model() = direct_model(HiGHS.Optimizer())

function build_basic(d)
    m = new_model()
    n = d.n
    @variable(m, x[1:n, 1:n])
    @variable(m, y[1:n, 1:n])
    @constraint(m, [i = 1:n, j = 1:n], x[i, j] - y[i, j] >= d.rhs[i])
    @constraint(m, [i = 1:n, j = 1:n], x[i, j] + y[i, j] >= 0)
    @objective(m, Min, 2 * sum(x) + sum(y))
    return m
end

function build_knapsack(d)
    m = new_model()
    @variable(m, 0 <= x[1:d.n] <= 1)
    @constraint(m, d.weight' * x <= d.capacity)
    @objective(m, Max, d.value' * x)
    return m
end

function build_dispatch(d)
    m = new_model()
    T, B, G, L, S = d.T, d.B, d.G, d.L, d.S
    @variable(m, 0 <= p[g = 1:G, t = 1:T] <= d.pmax[g, t])
    @variable(m, -20 <= f[1:L, 1:T] <= 20)
    @variable(m, 0 <= c[1:S, 1:T] <= 10)
    @variable(m, 0 <= dis[1:S, 1:T] <= 10)
    @variable(m, 0 <= e[1:S, 1:T] <= 60)
    gens_at = [findall(==(b - 1), d.gen_bus) for b in 1:B]
    lines_to = [findall(==(b - 1), d.line_to) for b in 1:B]
    lines_from = [findall(==(b - 1), d.line_from) for b in 1:B]
    storage_at = [findall(==(b - 1), d.storage_bus) for b in 1:B]
    @constraint(m, [b = 1:B, t = 1:T],
        sum(p[g, t] for g in gens_at[b]) + sum(f[l, t] for l in lines_to[b]) -
        sum(f[l, t] for l in lines_from[b]) + sum(dis[s, t] - c[s, t] for s in storage_at[b]) == d.load[b, t])
    @constraint(m, [s = 1:S, t = 1:T],
        e[s, t] - e[s, mod1(t - 1, T)] - 0.9 * c[s, t] + dis[s, t] / 0.9 == 0)
    @objective(m, Min, sum(d.cost[g] * p[g, t] for g in 1:G, t in 1:T))
    return m
end

function solve!(m, log_file)
    set_attribute(m, "log_to_console", false)
    set_attribute(m, "log_file", log_file)
    optimize!(m)
    for v in all_variables(m)
        value(v)
    end
    return objective_value(m)
end

const DATA = Dict("basic" => basic_data, "knapsack" => knapsack_data, "dispatch" => dispatch_data)
const BUILD = Dict("basic" => build_basic, "knapsack" => build_knapsack, "dispatch" => build_dispatch)

function run(problem, n, warmup, log_file)
    solve!(BUILD[problem](DATA[problem](warmup)), log_file * ".warmup")
    GC.gc()
    d = DATA[problem](n)
    t0 = time()
    m = BUILD[problem](d)
    t1 = time()
    objective = solve!(m, log_file)
    t2 = time()
    println("RESULT {\"build\": $(t1 - t0), \"total\": $(t2 - t0), \"objective\": $objective}")
end

run(ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]), ARGS[4])
