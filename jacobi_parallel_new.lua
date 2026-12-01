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
local function total(values)
    local sum = 0.0
    for i = 1, #values do sum = sum + values[i] end
    return sum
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
    return total(times), total(loopTimes), u:clone()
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

    return total(times), total(loopTimes), c:clone()
end

print("Grid: " .. gridName .. " (2D, refinements " .. numRefs .. ")")
print("Runs: " .. numRuns .. ", fixed solver iterations per run: " .. iterations)
approxSpace:print_statistic()

-- Report measured totals and arithmetic means.
local function measure(name, threads)
    local applyTime, applyLoop, correction =
        benchmark_preconditioner_apply(name, threads)
    local solveTime, solveLoop, solution =
        benchmark(name, threads)
    return {apply = applyTime, applyLoop = applyLoop,
            solve = solveTime, solveLoop = solveLoop,
            correction = correction, solution = solution}
end

local function check(a, b, label)
    local diff = a:clone()
    VecScaleAdd2(diff, 1.0, a, -1.0, b)
    local err = VecMaxNorm(diff)
    print(string.format("%s max difference:  %.3e (tolerance: %.3e)",
                        label, err, solutionTolerance))
    local passed = err <= solutionTolerance
    print(label .. " check: " .. (passed and "PASSED" or "FAILED"))
    return passed
end

local function print_time(label, elapsed, unit)
    print(string.format("%-42s %.9f s total (%.9f s/%s)",
                        label .. ":", elapsed, elapsed / numRuns, unit))
end

local function speedup(label, serial, parallel, threads)
    if serial > 0 and parallel > 0 then
        local s = serial / parallel
        print(string.format("%s speedup: %.3fx", label, s))
        print(string.format("%s time reduction: %.2f%%",
                            label, 100.0 * (1.0 - parallel / serial)))
        if threads and threads > 0 then
            print(string.format("%s efficiency (requested threads): %.2f%%",
                                label, 100.0 * s / threads))
        end
    else
        print(label .. " speedup: unavailable (zero/nonpositive timer)")
    end
end

local function report(label, r)
    print_time(label .. " apply", r.apply, "apply")
    print_time(label .. " apply correction loop", r.applyLoop, "apply")
    print_time("BiCGSTAB + " .. label, r.solve, "run")
    print_time(label .. " correction loop", r.solveLoop, "run")
end

print("Timing: measured totals and arithmetic means; seconds.")
print("GetClockS requires UG_POSIX for wall time; OpenMP loop uses steady_clock.")
print("Requested OpenMP threads: " .. numThreads .. " (0 = runtime maximum)")

if mode == "jac" then
    report("Jacobi", measure("jac", 1))
elseif mode == "parallel" then
    report("Parallel Jacobi", measure("jac_parallel", numThreads))
else
    local jac = measure("jac", 1)
    local one = measure("jac_parallel", 1)
    local par = measure("jac_parallel", numThreads)

    --print("\n=== Correctness ===")
    --local ok1 = check(jac.solution, par.solution, "Solution")
    --local ok2 = check(jac.correction, par.correction, "Correction")
    --local ok3 = check(one.solution, par.solution, "Solution (1/N threads)")
    --local ok4 = check(one.correction, par.correction, "Correction (1/N threads)")

    print("\n=== Original Jacobi vs. parallel Jacobi ===")
    print_time("Jacobi apply", jac.apply, "apply")
    print_time("Parallel Jacobi apply", par.apply, "apply")
    speedup("Preconditioner apply", jac.apply, par.apply)
    print_time("BiCGSTAB + Jacobi", jac.solve, "run")
    print_time("BiCGSTAB + parallel Jacobi", par.solve, "run")
    speedup("BiCGSTAB", jac.solve, par.solve)
    print_time("Jacobi correction loop", jac.solveLoop, "run")
    print_time("Parallel Jacobi correction loop", par.solveLoop, "run")
    print("Original loop speedup omitted: original Jacobi timer not verified.")

    print("\n=== Strong scaling: same OpenMP implementation ===")
    print_time("Jacobi (1 thread) apply", one.apply, "apply")
    print_time("Parallel Jacobi apply", par.apply, "apply")
    speedup("Preconditioner apply", one.apply, par.apply, numThreads)
    print_time("Jacobi (1 thread) apply correction loop", one.applyLoop, "apply")
    print_time("Parallel Jacobi apply correction loop", par.applyLoop, "apply")
    speedup("Apply correction-loop", one.applyLoop, par.applyLoop, numThreads)
    print_time("BiCGSTAB + Jacobi (1 thread)", one.solve, "run")
    print_time("BiCGSTAB + parallel Jacobi", par.solve, "run")
    speedup("BiCGSTAB", one.solve, par.solve, numThreads)
    print_time("Jacobi (1 thread) correction loop", one.solveLoop, "run")
    print_time("Parallel Jacobi correction loop", par.solveLoop, "run")
    speedup("Correction-loop", one.solveLoop, par.solveLoop, numThreads)

    if not (ok1 and ok2 and ok3 and ok4) then
        error("Correctness check FAILED; benchmark speedups are not valid.")
    end
end