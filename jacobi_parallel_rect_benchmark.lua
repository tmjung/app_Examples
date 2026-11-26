-- Compare the original and OpenMP Jacobi preconditioners on a regularly
-- refined 2D square grid. GetClockS measures elapsed wall-clock time.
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

util.CheckAndPrintHelp("Jacobi preconditioner benchmark on a 2D rectangle")

if numRuns < 1 or iterations < 1 or numRefs < 0 then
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

local function create_preconditioner(precondName)
    if precondName == "jac" then
        return Jacobi(0.66)
    end

    local preconditioner = Jacobi_Parallel_Neu(0.66)
    preconditioner:set_num_threads(numThreads)
    return preconditioner
end

local function benchmark(precondName)
    local preconditioner = create_preconditioner(precondName)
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
    local elapsed = 0.0
    for run = 1, numRuns do
        u:set(0.0)
        local startTime = GetClockS()
        solver:apply(u, b)
        elapsed = elapsed + GetClockS() - startTime
    end
    return elapsed, preconditioner:get_loop_time(), u:clone()
end

local function benchmark_preconditioner_apply(precondName)
    local preconditioner = create_preconditioner(precondName)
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

    local elapsed = 0.0
    for run = 1, numRuns do
        local startTime = GetClockS()
        if not preconditioner:apply(c, d) then
            error("Preconditioner apply failed for " .. precondName)
        end
        elapsed = elapsed + GetClockS() - startTime
    end

    return elapsed, preconditioner:get_loop_time()
end

print("Grid: " .. gridName .. " (2D, refinements " .. numRefs .. ")")
print("Runs: " .. numRuns .. ", fixed solver iterations per run: " .. iterations)
approxSpace:print_statistic()

local jacApplyTime, jacApplyLoopTime = benchmark_preconditioner_apply("jac")
local parallelApplyTime, parallelApplyLoopTime =
    benchmark_preconditioner_apply("jac_parallel")
local jacTime, jacLoopTime, jacSolution = benchmark("jac")
local parallelTime, parallelLoopTime, parallelSolution = benchmark("jac_parallel")
local jacAverage = jacTime / numRuns
local parallelAverage = parallelTime / numRuns
local jacApplyAverage = jacApplyTime / numRuns
local parallelApplyAverage = parallelApplyTime / numRuns

local solutionDifference = jacSolution:clone()
VecScaleAdd2(solutionDifference, 1.0, jacSolution, -1.0, parallelSolution)
local solutionMaxDifference = VecMaxNorm(solutionDifference)

print(string.format("Solution max difference:  %.3e (tolerance: %.3e)",
                    solutionMaxDifference, solutionTolerance))
if solutionMaxDifference <= solutionTolerance then
    print("Solution check: PASSED")
else
    print("Solution check: FAILED")
end

--print(string.format("Jacobi apply total:          %.6f s (%.6f s/apply)",
--                    jacApplyTime, jacApplyAverage))
--print(string.format("Parallel Jacobi apply total: %.6f s (%.6f s/apply)",
--                    parallelApplyTime, parallelApplyAverage))
--if jacApplyTime > 0 and parallelApplyTime > 0 then
--    print(string.format("Preconditioner apply speedup: %.3fx",
--                        jacApplyTime / parallelApplyTime))
--end
--print(string.format("Jacobi apply correction loop:          %.6f s total (%.6f s/apply)",
--                    jacApplyLoopTime, jacApplyLoopTime / numRuns))
--print(string.format("Parallel Jacobi apply correction loop: %.6f s total (%.6f s/apply)",
--                    parallelApplyLoopTime, parallelApplyLoopTime / numRuns))

print(string.format("BiCGSTAB + Jacobi total:          %.6f s (%.6f s/run)", jacTime, jacAverage))
print(string.format("BiCGSTAB + parallel Jacobi total: %.6f s (%.6f s/run)", parallelTime, parallelAverage))
print(string.format("Jacobi correction loop:          %.6f s total (%.6f s/run)",
                    jacLoopTime, jacLoopTime / numRuns))
print(string.format("Parallel Jacobi correction loop: %.6f s total (%.6f s/run)",
                    parallelLoopTime, parallelLoopTime / numRuns))
if jacTime > 0 and parallelTime > 0 then
    print(string.format("BiCGSTAB speedup (Jacobi / parallel Jacobi): %.3fx",
                        jacTime / parallelTime))
    print(string.format("BiCGSTAB elapsed-time reduction: %.2f%%",
                        100.0 * (1.0 - parallelTime / jacTime)))
else
    print("Speedup: unavailable (elapsed time rounded to zero)")
end
if jacLoopTime > 0 and parallelLoopTime > 0 then
    print(string.format("Correction-loop speedup: %.3fx", jacLoopTime / parallelLoopTime))
    print(string.format("Correction-loop time reduction: %.2f%%",
                        100.0 * (1.0 - parallelLoopTime / jacLoopTime)))
else
    print("Correction-loop speedup: unavailable (loop time rounded to zero)")
end
