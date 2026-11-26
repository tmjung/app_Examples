-- Compare the original and OpenMP Jacobi preconditioners on the same
-- assembled Laplace system. GetClockS measures elapsed wall-clock time.
ug_load_script("ug_util.lua")
ug_load_script("util/refinement_util.lua")

dim = util.GetParamNumber("-dim", 2, "Dimension of the problem", {2, 3})
gridName = util.GetParam("-grid", "grids/laplace_sphere_" .. dim .. "d.ugx",
                         "Filename of underlying grid")
numRefs = util.GetParamNumber("-numRefs", 3, "Number of refinements")
numThreads = util.GetParamNumber("-numThreads", 0,
                                 "OpenMP threads for jac_parallel; 0 uses runtime maximum")
numRuns = util.GetParamNumber("-numRuns", 10, "Number of repeated solver runs")
iterations = util.GetParamNumber("-iterations", 5,
                                 "Fixed solver iterations per run")

util.CheckAndPrintHelp("Jacobi preconditioner benchmark")

if numRuns < 1 or iterations < 1 then
    error("-numRuns and -iterations must be positive")
end

InitUG(dim, AlgebraType("CPU", 1))

local requiredSubsets = {"Inner", "bndNegative", "bndPositive"}
local dom = util.CreateDomain(gridName, 0, requiredSubsets)
util.refinement.CreateRegularHierarchy(dom, numRefs, true)

local approxSpace = ApproximationSpace(dom)
approxSpace:add_fct("c", "Lagrange", 1)
approxSpace:init_levels()
approxSpace:init_top_surface()

local elemDisc = ConvectionDiffusion("c", "Inner", "fv1")
elemDisc:set_diffusion(ConstUserMatrix(1.0))
elemDisc:set_source(0)

local dirichletBND = DirichletBoundary()
dirichletBND:add(-1, "c", "bndNegative")
dirichletBND:add(1, "c", "bndPositive")

local domainDisc = DomainDiscretization(approxSpace)
domainDisc:add(elemDisc)
domainDisc:add(dirichletBND)

local A = AssembledLinearOperator(domainDisc)
local u = GridFunction(approxSpace)
local b = GridFunction(approxSpace)
u:set(0.0)
domainDisc:adjust_solution(u)
domainDisc:assemble_linear(A, b)

local function benchmark(precondName)
    local preconditioner
    if precondName == "jac" then
        preconditioner = Jacobi(0.66)
    else
        preconditioner = Jacobi_Parallel(0.66)
        preconditioner:set_num_threads(numThreads)
    end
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

    -- Warm up runtime and caches before the measured repetitions.
    u:set(0.0)
    solver:apply(u, b)
    preconditioner:reset_loop_time()
    local elapsed = 0.0
    for run = 1, numRuns do
        u:set(0.0)
        local startTime = GetClockS()
        solver:apply(u, b)
        elapsed = elapsed + GetClockS() - startTime
    end
    return elapsed, preconditioner:get_loop_time()
end

print("Grid: " .. gridName .. " (dimension " .. dim .. ", refinements " .. numRefs .. ")")
print("Runs: " .. numRuns .. ", fixed solver iterations per run: " .. iterations)
approxSpace:print_statistic()

local jacTime, jacLoopTime = benchmark("jac")
local parallelTime, parallelLoopTime = benchmark("jac_parallel")
local jacAverage = jacTime / numRuns
local parallelAverage = parallelTime / numRuns

print(string.format("Jacobi total:          %.6f s (%.6f s/run)", jacTime, jacAverage))
print(string.format("Parallel Jacobi total: %.6f s (%.6f s/run)", parallelTime, parallelAverage))
print(string.format("Jacobi correction loop:          %.6f s total (%.6f s/run)",
                    jacLoopTime, jacLoopTime / numRuns))
print(string.format("Parallel Jacobi correction loop: %.6f s total (%.6f s/run)",
                    parallelLoopTime, parallelLoopTime / numRuns))
if jacTime > 0 and parallelTime > 0 then
    print(string.format("Speedup (Jacobi / parallel): %.3fx", jacTime / parallelTime))
    print(string.format("Elapsed-time reduction: %.2f%%",
                        100.0 * (1.0 - parallelTime / jacTime)))
else
    print("Speedup: unavailable (parallel elapsed time rounded to zero)")
end
if jacLoopTime > 0 and parallelLoopTime > 0 then
    print(string.format("Correction-loop speedup: %.3fx", jacLoopTime / parallelLoopTime))
    print(string.format("Correction-loop time reduction: %.2f%%",
                        100.0 * (1.0 - parallelLoopTime / jacLoopTime)))
else
    print("Correction-loop speedup: unavailable (loop time rounded to zero)")
end
