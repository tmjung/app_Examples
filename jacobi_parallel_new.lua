-- Compare the original and OpenMP Jacobi preconditioners on a regularly
-- refined 2D square grid. GetClockS is wall time only with UG_POSIX.
-- The OpenMP correction-loop timer uses std::chrono::steady_clock.
ug_load_script("ug_util.lua")
ug_load_script("util/refinement_util.lua")
AssertPluginsLoaded({"ConvectionDiffusion"})

local gridName = util.GetParam("-grid", "grids/laplace_sample_grid_2d.ugx",
                               "2D rectangular grid")
local numRefs = util.GetParamNumber("-numRefs", 5, "Number of refinements")
local numThreads = util.GetParamNumber("-numThreads", 0,
                                       "OpenMP threads; 0 uses runtime maximum")
local numRuns = util.GetParamNumber("-numRuns", 10,
                                    "Number of repeated solver runs")
local iterations = util.GetParamNumber("-iterations", 5,
                                       "Fixed solver iterations per run")
local solutionTolerance = util.GetParamNumber("-solutionTolerance", 1e-9,
                                             "Absolute tolerance for solution comparison")

local mode = util.GetParam("-mode", "compare", "compare, jac or parallel")

local function median(values)
    table.sort(values)
    local n = #values
    if n % 2 == 1 then return values[(n+1)/2] end
    return (values[n/2] + values[n/2+1])/2
end

util.CheckAndPrintHelp("Jacobi preconditioner benchmark on a 2D rectangle")

if mode ~= "compare" and mode ~= "jac" and mode ~= "parallel" then
    error("Invalid -mode")
end
if numRuns < 1 or iterations < 1 or numRefs < 0 or numThreads < 0 then
    error("-numRuns and -iterations must be positive; -numRefs must be non-negative")
end

InitUG(2, AlgebraType("CPU", 1))

local dom = util.CreateDomain(gridName, 0, {"Inner", "Boundary"})
util.refinement.CreateRegularHierarchy(dom, numRefs, true)

local approxSpace = ApproximationSpace(dom)
approxSpace:add_fct("c", "Lagrange", 1)
approxSpace:init_levels()
approxSpace:init_top_surface()

local elemDisc = ConvectionDiffusion("c", "Inner", "fv1")
elemDisc:set_diffusion(1.0)
elemDisc:set_source(0)

local dirichletBND = DirichletBoundary()
dirichletBND:add(1, "c", "Boundary")

local domainDisc = DomainDiscretization(approxSpace)
domainDisc:add(elemDisc)
domainDisc:add(dirichletBND)

local A = AssembledLinearOperator(domainDisc)
local u = GridFunction(approxSpace)
local b = GridFunction(approxSpace)
u:set(0.0)
domainDisc:adjust_solution(u)
domainDisc:assemble_linear(A, b)

local warmup = true

local function create_preconditioner(precondName, threads)
    if precondName == "jac" then
        return Jacobi(0.66)
    end

    local preconditioner = Jacobi_Parallel_Neu(0.66)
    preconditioner:set_num_threads(threads)
    return preconditioner
end

local function benchmark(precondName, threads)
    local preconditioner = create_preconditioner(precondName, threads)
    preconditioner:enable_loop_timing(true)

    local solverDesc = {
        type = "bicgstab",
        precond = preconditioner,
        convCheck = {
            name = "standard",
            iterations = iterations,
            absolute = 1e-30,
            reduction = 1e-30,
            verbose = false
        }
    }
    local solver = util.solver.CreateSolver(solverDesc)
    solver:init(A, u)

    if warmup then
        -- Warm up runtime und caches. Siehe Google benchmark 
        u:set(0.0)
        solver:apply(u, b)
    end
    preconditioner:reset_loop_time()
    local times, loopTimes = {}, {}
    for run = 1, numRuns do
        u:set(0.0)
        preconditioner:reset_loop_time()
        local startTime = GetClockS()
        solver:apply(u, b)
        times[run] = GetClockS() - startTime
        loopTimes[run] = preconditioner:get_loop_time()
    end
    return median(times), median(loopTimes), u:clone()
end

local function benchmark_preconditioner_apply(precondName, threads)
    local preconditioner = create_preconditioner(precondName, threads)
    preconditioner:enable_loop_timing(true)
    if not preconditioner:init(A) then
        error("Failed to initialize preconditioner " .. precondName)
    end

    local d = b:clone()
    local c = b:clone()

    if warmup then
        if not preconditioner:apply(c, d) then
            error("Warm-up apply failed for preconditioner " .. precondName)
        end
    end
    preconditioner:reset_loop_time()

    local times, loopTimes = {}, {}
    for run = 1, numRuns do
        preconditioner:reset_loop_time()
        local startTime = GetClockS()
        if not preconditioner:apply(c, d) then
            error("Preconditioner apply failed for " .. precondName)
        end
        times[run] = GetClockS() - startTime
        loopTimes[run] = preconditioner:get_loop_time()
    end

    return median(times), median(loopTimes), c:clone()
end

print("Grid: " .. gridName .. " (2D, refinements " .. numRefs .. ")")
print("Runs: " .. numRuns .. ", fixed solver iterations per run: " .. iterations)
approxSpace:print_statistic()

-- Report medians per run/apply, not cumulative sums.
local function measure(name, threads, label)
    local applyTime, applyLoop, correction = benchmark_preconditioner_apply(name, threads)
    local solveTime, solveLoop, solution = benchmark(name, threads)
    local r = {apply = applyTime, applyLoop = applyLoop,
               solve = solveTime, solveLoop = solveLoop,
               correction = correction, solution = solution}
    print(string.format("%s | apply %.9g s | apply loop %.9g s | solver %.9g s | solver loop %.9g s",
                        label, r.apply, r.applyLoop, r.solve, r.solveLoop))
    return r
end

local function check(a, b, label)
    local diff = a:clone()
    VecScaleAdd2(diff, 1.0, a, -1.0, b)
    local err = VecMaxNorm(diff)
    print(string.format("%s: %.3e (tolerance %.3e)", label, err, solutionTolerance))
    if not (err <= solutionTolerance) then error(label .. " FAILED") end
end

local function speedup(label, a, b, threads)
    if a > 0 and b > 0 then
        local s = a / b
        print(string.format("%s: %.3fx", label, s))
        if threads > 0 then
            print(string.format("  Efficiency (requested threads): %.2f%%", 100*s/threads))
        end
    else
        print(label .. ": unavailable (zero/nonpositive timer)")
    end
end

print("Timing: median per run/apply; seconds. GetClockS requires UG_POSIX for wall time.")
print("Requested OpenMP threads: " .. numThreads .. " (0 = runtime maximum)")
if mode == "jac" then
    measure("jac", 1, "Original Jacobi")
elseif mode == "parallel" then
    measure("jac_parallel", numThreads, "OpenMP Jacobi")
else
    local jac = measure("jac", 1, "Original Jacobi")
    local one = measure("jac_parallel", 1, "OpenMP Jacobi (1 thread)")
    local par = measure("jac_parallel", numThreads, "OpenMP Jacobi (requested threads)")
    check(jac.correction, par.correction, "Correction check original/parallel")
    check(jac.solution, par.solution, "Solution check original/parallel")
    check(one.correction, par.correction, "Correction check 1/N threads")
end
