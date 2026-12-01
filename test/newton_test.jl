"""
Test suite for BatchSolve.newton!

Interface: newton!(f!, y, x; kwargs...)
  f! is mutating: f!(y, x)
  y must be pre-allocated and pre-filled before calling.
  retcode/iters shape matches x shape along batchdim:
    x shape (n,)   batchdim=1 → retcode/iters shape (n, 1)
    x shape (1,n)  batchdim=2 → retcode/iters shape (1, n)
  Default convergence: reltol=sqrt(eps(eltype(x))), abstol=sqrt(eps(eltype(y)))
  ~1e-8 for Float64 in practice, not 1e-12.
"""

using Random
using SparseArrays
using BatchSolve
import BatchSolve: RETCODE_SUCCESS, RETCODE_FAILURE, RETCODE_MAXITER

# ===========================================================================
# 1-18: Scalar (non-batched)
# ===========================================================================

@testset "1. Linear f(x)=x-c" begin
    y = [0.0]; x = [0.0]; y[1] = x[1] - 3.7
    sol = newton!((y,x)->(y[1]=x[1]-3.7), y, x)
    @test sol.retcode == RETCODE_SUCCESS
    @test sol.u[1] ≈ 3.7
end

@testset "2. Quadratic x^2-2, root at sqrt(2)" begin
    f!(y,x) = (y[1] = x[1]^2 - 2.0)
    x = [1.0]; y = [x[1]^2 - 2.0]
    sol = newton!(f!, y, x)
    @test sol.retcode == RETCODE_SUCCESS
    @test sol.u[1] ≈ sqrt(2.0)
    @test sol.u[1] > 0
end

@testset "3. Trig sin(x), root near pi" begin
    f!(y,x) = (y[1] = sin(x[1]))
    x = [3.0]; y = [sin(3.0)]
    sol = newton!(f!, y, x)
    @test sol.retcode == RETCODE_SUCCESS
    @test sol.u[1] ≈ π
end

@testset "4. Exponential exp(x)-3" begin
    f!(y,x) = (y[1] = exp(x[1]) - 3.0)
    x = [1.0]; y = [exp(1.0) - 3.0]
    sol = newton!(f!, y, x)
    @test sol.retcode == RETCODE_SUCCESS
    @test sol.u[1] ≈ log(3.0)
end

@testset "5. Multiple roots: initial guess selects branch" begin
    f!(y,x) = (y[1] = x[1]^2 - 4.0)
    xp = [1.5]; yp = [xp[1]^2 - 4.0]
    xn = [-1.5]; yn = [xn[1]^2 - 4.0]
    @test newton!(f!, yp, xp).u[1] ≈  2.0
    @test newton!(f!, yn, xn).u[1] ≈ -2.0
end

@testset "6. High-multiplicity root (x-1)^3: converges linearly" begin
    f!(y,x) = (y[1] = (x[1] - 1.0)^3)
    x = [0.5]; y = [(0.5 - 1.0)^3]
    sol = newton!(f!, y, x; abstol=1e-30, reltol=1e-30)
    @test sol.u[1] ≈ 1.0
end

@testset "7. 2D linear system" begin
    A = [2.0 1.0; 1.0 3.0]; b = [5.0; 10.0]
    f!(y,x) = (y .= A * x .- b)
    x = [0.0; 0.0]; y = A*x .- b
    sol = newton!(f!, y, x)
    @test sol.retcode == RETCODE_SUCCESS
    @test sol.u ≈ A \ b
end

@testset "8. 3D linear system" begin
    A = [4.0 1 0; 2 5 1; 0 1 3]; b = [7.0; 14; 9]
    f!(y,x) = (y .= A * x .- b)
    x = zeros(3); y = A*x .- b
    sol = newton!(f!, y, x)
    @test sol.retcode == RETCODE_SUCCESS
    @test sol.u ≈ A \ b
end

@testset "9. Nonlinear 2D: unit circle + diagonal" begin
    f!(y,x) = (y[1] = x[1]^2 + x[2]^2 - 1; y[2] = x[1] - x[2])
    x = [0.6; 0.6]; y = zeros(2); f!(y, x)
    sol = newton!(f!, y, x)
    @test sol.retcode == RETCODE_SUCCESS
    @test sol.u ≈ fill(1/sqrt(2), 2)
end

@testset "10. retcode == RETCODE_SUCCESS on convergence" begin
    f!(y,x) = (y[1] = x[1] - 1.0)
    x = [0.0]; y = [-1.0]
    @test newton!(f!, y, x).retcode == RETCODE_SUCCESS
end

@testset "11. retcode valid UInt8 with maxiter=1" begin
    f!(y,x) = (y[1] = x[1]^2 - 2.0)
    x = [100.0]; y = [x[1]^2 - 2.0]
    sol = newton!(f!, y, x; maxiter=1)
    @test sol.retcode isa UInt8
    @test sol.retcode in (RETCODE_SUCCESS, RETCODE_MAXITER)
end

@testset "12. retcode == RETCODE_FAILURE on singular Jacobian" begin
    f!(y,x) = (y[1] = x[1]^2)
    x = [0.0]; y = [0.0]
    @test newton!(f!, y, x).retcode == RETCODE_FAILURE
end

@testset "13. iters is non-negative integer" begin
    f!(y,x) = (y[1] = x[1] - 2.5)
    x = [0.0]; y = [-2.5]
    sol = newton!(f!, y, x)
    @test sol.iters >= 0
    @test sol.iters isa Integer
end

@testset "14. u contains the root: residual near zero" begin
    f!(y,x) = (y[1] = cos(x[1]) - 0.5)
    x = [1.0]; y = [cos(1.0) - 0.5]
    sol = newton!(f!, y, x)
    @test sol.retcode == RETCODE_SUCCESS
    @test cos(sol.u[1]) ≈ 0.5
end

@testset "15. jac size scalar (1,1)" begin
    f!(y,x) = (y[1] = x[1] - 1.0)
    x = [0.0]; y = [-1.0]
    @test size(newton!(f!, y, x).jac) == (1, 1)
end

@testset "15b. jac size 2D is (2,2)" begin
    f!(y,x) = (y .= x .- 1.0)
    x = zeros(2); y = x .- 1.0
    sol = newton!(f!, y, x)
    @test size(sol.jac, 1) == 2
    @test size(sol.jac, 2) == 2
end

@testset "16. Loose abstol needs fewer iters than tight" begin
    f!(y,x) = (y[1] = x[1]^3 - 2.0)
    xt = [1.0]; yt = [xt[1]^3 - 2.0]
    xl = [1.0]; yl = [xl[1]^3 - 2.0]
    tight = newton!(f!, yt, xt; abstol=1e-12)
    loose = newton!(f!, yl, xl; abstol=1e-2)
    @test tight.retcode == RETCODE_SUCCESS
    @test loose.retcode == RETCODE_SUCCESS
    @test loose.iters <= tight.iters
    @test tight.u[1] ≈ 2^(1/3)
end

@testset "17. Float32 type preserved" begin
    f!(y,x) = (y[1] = x[1] - 1.5f0)
    x = Float32[0.0]; y = Float32[-1.5]
    sol = newton!(f!, y, x)
    @test eltype(sol.u) == Float32
    @test sol.retcode == RETCODE_SUCCESS
    @test sol.u[1] ≈ 1.5f0
end

@testset "18. reltol parameter" begin
    f!(y,x) = (y[1] = x[1] - Float64(π))
    x = [0.0]; y = [-Float64(π)]
    sol = newton!(f!, y, x; reltol=1e-14)
    @test sol.retcode == RETCODE_SUCCESS
    @test sol.u[1] ≈ π
end

# ===========================================================================
# 19-30: Batched batchdim=1
# Note: for x shape (n,), retcode/iters shape is (n, 1)
# ===========================================================================

@testset "19. Batch 1D linear, batchdim=1, n=10" begin
    cs = collect(LinRange(1.0, 10.0, 10))
    f!(y,x) = (y .= x .- cs)
    x = zeros(10); y = x .- cs
    sol = newton!(f!, y, x; batchdim=1)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test sol.u ≈ cs
end

@testset "20. Batch 1D quadratic x^2=p, batchdim=1" begin
    ps = collect(LinRange(1.0, 4.0, 20))
    f!(y,x) = (y .= x.^2 .- ps)
    x = ones(20); y = x.^2 .- ps
    sol = newton!(f!, y, x; batchdim=1)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test sol.u ≈ sqrt.(ps)
end

@testset "21. Batch 1D trig sin(x)=c, batchdim=1" begin
    cs = collect(LinRange(0.1, 0.9, 9))
    f!(y,x) = (y .= sin.(x) .- cs)
    x = asin.(cs) .+ 0.1; y = sin.(x) .- cs
    sol = newton!(f!, y, x; batchdim=1)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test sin.(sol.u) ≈ cs
end

@testset "22. Large batch n=1000, batchdim=1" begin
    cs = rand(MersenneTwister(42), 1000) .* 10
    f!(y,x) = (y .= x .- cs)
    x = zeros(1000); y = x .- cs
    sol = newton!(f!, y, x; batchdim=1)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test sol.u ≈ cs
end

@testset "23. 2D systems batched, batchdim=1" begin
    P = rand(MersenneTwister(7), 50, 2)
    f!(y,x) = (y[:,1] .= 2 .* x[:,1] .- P[:,1]; y[:,2] .= 3 .* x[:,2] .- P[:,2])
    x = zeros(50, 2); y = similar(x); f!(y, x)
    sol = newton!(f!, y, x; batchdim=1)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test sol.u[:,1] ≈ P[:,1] ./ 2
    @test sol.u[:,2] ≈ P[:,2] ./ 3
end

@testset "24. Heterogeneous difficulty: cubic roots, batchdim=1" begin
    cs = collect(LinRange(0.5, 2.0, 20))
    f!(y,x) = (y .= x.^3 .- cs)
    x = ones(20); y = x.^3 .- cs
    sol = newton!(f!, y, x; batchdim=1)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test sol.u ≈ cs.^(1/3)
end

@testset "25. retcode/iters shape for 1D batch, batchdim=1" begin
    # x shape (15,) → retcode/iters shape (15, 1)
    cs = ones(15)
    f!(y,x) = (y .= x .- cs)
    x = zeros(15); y = x .- cs
    sol = newton!(f!, y, x; batchdim=1)
    @test size(sol.retcode) == (15, 1)
    @test size(sol.iters)   == (15, 1)
    @test eltype(sol.retcode) == UInt8
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test all(sol.iters .>= 0)
end

@testset "26. retcode/iters shape for 2D batch, batchdim=1" begin
    # x shape (10, 2) → retcode/iters shape (10, 1)
    P = rand(MersenneTwister(3), 10, 2)
    f!(y,x) = (y[:,1] .= x[:,1] .- P[:,1]; y[:,2] .= x[:,2] .- P[:,2])
    x = zeros(10, 2); y = similar(x); f!(y, x)
    sol = newton!(f!, y, x; batchdim=1)
    @test size(sol.retcode) == (10, 1)
    @test size(sol.iters)   == (10, 1)
    @test all(sol.retcode .== RETCODE_SUCCESS)
end

@testset "27. Each lane matches its root, batchdim=1" begin
    cs = [1.0, 2.0, 3.0, 4.0, 5.0]
    f!(y,x) = (y .= x .- cs)
    x = zeros(5); y = x .- cs
    sol = newton!(f!, y, x; batchdim=1)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test sol.u ≈ cs
end

@testset "28. Singular J lanes → RETCODE_FAILURE, good lanes → RETCODE_SUCCESS, batchdim=1" begin
    cs = [0.0, 1.0, 0.0, 1.0]
    x0 = [0.0, 1.0, 0.0, 1.0]
    f!(y,x) = (y .= x.^2 .- cs)
    y = x0.^2 .- cs
    sol = newton!(f!, y, copy(x0); batchdim=1)
    @test sol.retcode[1] == RETCODE_FAILURE
    @test sol.retcode[3] == RETCODE_FAILURE
    @test sol.retcode[2] == RETCODE_SUCCESS
    @test sol.retcode[4] == RETCODE_SUCCESS
end

@testset "29. All u values in expected range, batchdim=1" begin
    cs = rand(MersenneTwister(11), 100) .+ 0.1
    f!(y,x) = (y .= x .- cs)
    x = zeros(100); y = x .- cs
    sol = newton!(f!, y, x; batchdim=1)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test all(sol.u .>= 0.0)
    @test all(sol.u .<= 2.0)
end

@testset "30. Permutation invariance, batchdim=1" begin
    n    = 20
    cs   = collect(LinRange(0.1, 2.0, n))
    perm = randperm(MersenneTwister(3), n)
    f1!(y,x) = (y .= x .- cs)
    f2!(y,x) = (y .= x .- cs[perm])
    x1 = zeros(n); y1 = x1 .- cs
    x2 = zeros(n); y2 = x2 .- cs[perm]
    sol1 = newton!(f1!, y1, x1; batchdim=1)
    sol2 = newton!(f2!, y2, x2; batchdim=1)
    @test sol1.u ≈ sol2.u[invperm(perm)]
end

# ===========================================================================
# 31-35: Batched batchdim=2
# Note: for x shape (1,n), retcode/iters shape is (1, n)
# ===========================================================================

@testset "31. Batch 1D linear, batchdim=2, n=10" begin
    cs = reshape(collect(LinRange(1.0, 10.0, 10)), 1, 10)
    f!(y,x) = (y .= x .- cs)
    x = zeros(1, 10); y = x .- cs
    sol = newton!(f!, y, x; batchdim=2)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test vec(sol.u) ≈ vec(cs)
end

@testset "32. Large batch n=1000, batchdim=2" begin
    cs = rand(MersenneTwister(42), 1, 1000)
    f!(y,x) = (y .= x .- cs)
    x = zeros(1, 1000); y = x .- cs
    sol = newton!(f!, y, x; batchdim=2)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test sol.u ≈ cs
end

@testset "33. 2D systems batched, batchdim=2" begin
    P = rand(MersenneTwister(7), 2, 50)
    f!(y,x) = (y[1,:] .= 2 .* x[1,:] .- P[1,:]; y[2,:] .= 3 .* x[2,:] .- P[2,:])
    x = zeros(2, 50); y = similar(x); f!(y, x)
    sol = newton!(f!, y, x; batchdim=2)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test sol.u[1,:] ≈ P[1,:] ./ 2
    @test sol.u[2,:] ≈ P[2,:] ./ 3
end

@testset "34. retcode/iters shape for batchdim=2" begin
    # x shape (1, 30) → retcode/iters shape (1, 30)
    cs = rand(MersenneTwister(1), 1, 30)
    f!(y,x) = (y .= x .- cs)
    x = zeros(1, 30); y = x .- cs
    sol = newton!(f!, y, x; batchdim=2)
    @test size(sol.retcode) == (1, 30)
    @test size(sol.iters)   == (1, 30)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test all(sol.iters .>= 0)
end

@testset "35. batchdim=1 and batchdim=2 give same answers" begin
    cs  = rand(MersenneTwister(99), 20)
    f1!(y,x) = (y .= x .- cs)
    cs2 = reshape(cs, 1, 20)
    f2!(y,x) = (y .= x .- cs2)
    x1 = zeros(20);    y1 = x1 .- cs
    x2 = zeros(1, 20); y2 = x2 .- cs2
    sol1 = newton!(f1!, y1, x1; batchdim=1)
    sol2 = newton!(f2!, y2, x2; batchdim=2)
    @test vec(sol1.u) ≈ vec(sol2.u)
    @test all(vec(sol1.retcode) .== vec(sol2.retcode))
end

# ===========================================================================
# 36-45: Edge cases
# ===========================================================================

@testset "36. Already at root: converges in <=1 iters" begin
    f!(y,x) = (y[1] = x[1] - 1.0)
    x = [1.0]; y = [0.0]
    sol = newton!(f!, y, x)
    @test sol.retcode == RETCODE_SUCCESS
    @test sol.u[1] ≈ 1.0
    @test sol.iters <= 1
end

@testset "37. maxiter=1: no error, result is finite" begin
    f!(y,x) = (y[1] = x[1]^2 - 2.0)
    x = [100.0]; y = [x[1]^2 - 2.0]
    sol = newton!(f!, y, x; maxiter=1)
    @test !isnan(sol.u[1])
    @test sol.retcode isa UInt8
end

@testset "38. Very tight abstol=1e-14" begin
    f!(y,x) = (y[1] = x[1] - sqrt(2.0))
    x = [1.0]; y = [1.0 - sqrt(2.0)]
    sol = newton!(f!, y, x; abstol=1e-14)
    @test sol.retcode == RETCODE_SUCCESS
    @test sol.u[1] ≈ sqrt(2.0)
end

@testset "39. Loose abstol fewer iters than tight" begin
    f!(y,x) = (y[1] = sin(x[1]))
    xt = [3.0]; yt = [sin(3.0)]
    xl = [3.0]; yl = [sin(3.0)]
    tight = newton!(f!, yt, xt; abstol=1e-14)
    loose = newton!(f!, yl, xl; abstol=1e-2)
    @test tight.retcode == RETCODE_SUCCESS
    @test loose.retcode == RETCODE_SUCCESS
    @test loose.iters <= tight.iters
end

@testset "40. Invalid batchdim raises error" begin
    f!(y,x) = (y .= x)
    y = zeros(4); x = zeros(4)
    @test_throws Exception newton!(f!, copy(y), copy(x); batchdim=3)
    @test_throws Exception newton!(f!, copy(y), copy(x); batchdim=0)
end

@testset "41. Reproducibility: identical calls give identical results" begin
    f!(y,x) = (y[1] = x[1]^2 - 3.0)
    x1 = [1.0]; y1 = [x1[1]^2 - 3.0]
    x2 = [1.0]; y2 = [x2[1]^2 - 3.0]
    sol1 = newton!(f!, y1, x1)
    sol2 = newton!(f!, y2, x2)
    @test sol1.u      == sol2.u
    @test sol1.retcode == sol2.retcode
    @test sol1.iters   == sol2.iters
end

@testset "42. Residual near zero at returned u" begin
    f!(y,x) = (y[1] = x[1]^3 - 5.0)
    x = [1.5]; y = [x[1]^3 - 5.0]
    sol = newton!(f!, y, x)
    @test sol.retcode == RETCODE_SUCCESS
    @test sol.u[1]^3 ≈ 5.0
end

@testset "43. Batch vs serial: same cubic roots, batchdim=1" begin
    cs = collect(1.0:10.0)
    f!(y,x) = (y .= x.^3 .- cs)
    x = ones(10); y = x.^3 .- cs
    sol_batch = newton!(f!, y, x; batchdim=1)
    roots_serial = map(1:10) do i
        fi!(y,x) = (y[1] = x[1]^3 - cs[i])
        xi = [1.0]; yi = [xi[1]^3 - cs[i]]
        newton!(fi!, yi, xi).u[1]
    end
    @test all(sol_batch.retcode .== RETCODE_SUCCESS)
    @test sol_batch.u ≈ roots_serial
end

@testset "44. x0 already at root: immediately succeeds, batchdim=1" begin
    cs = collect(1.0:5.0)
    f!(y,x) = (y .= x .- cs)
    x = copy(cs); y = x .- cs   # y = 0 everywhere
    sol = newton!(f!, y, x; batchdim=1)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test all(sol.iters .<= 1)
end

@testset "45. maxiter=1 from far start → not RETCODE_SUCCESS, batchdim=1" begin
    cs = zeros(5)
    f!(y,x) = (y .= x.^3 .- cs)
    x = fill(1e6, 5); y = x.^3 .- cs
    sol = newton!(f!, y, x; batchdim=1, maxiter=1)
    @test all(sol.retcode .!= RETCODE_SUCCESS)
end

# ===========================================================================
# 46-50: make_linear_solver CPU closures
# ===========================================================================

@testset "46. make_linear_solver(nothing) solves J*dx=-y" begin
    y  = [3.0; 4.0]
    J  = [2.0 0.0; 0.0 4.0]
    dx = zeros(2)
    solve! = BatchSolve.make_linear_solver(nothing, y, zeros(2), nothing)
    solve!(dx, J, -y)
    @test dx ≈ [-1.5; -1.0]
end

@testset "47. make_linear_solver batchdim=1: two 1x1 systems" begin
    y  = [4.0; 6.0]
    J  = sparse([1, 2], [1, 2], [2.0, 3.0], 2, 2)
    dx = zeros(2)
    solve! = BatchSolve.make_linear_solver(nothing, reshape(y, 2, 1), reshape(zeros(2), 2, 1), 1)
    solve!(dx, J, -y)
    @test dx[1] ≈ -2.0
    @test dx[2] ≈ -2.0
end

@testset "48. make_linear_solver batchdim=2: two 1x1 systems" begin
    y  = [4.0; 6.0]
    J  = sparse([1, 2], [1, 2], [2.0, 3.0], 2, 2)
    dx = zeros(2)
    solve! = BatchSolve.make_linear_solver(nothing, reshape(y, 1, 2), reshape(zeros(2), 1, 2), 2)
    solve!(dx, J, -y)
    @test dx[1] ≈ -2.0
    @test dx[2] ≈ -2.0
end

@testset "49. Singular J in batchdim=1 → NaN for that lane only" begin
    y  = [1.0; 2.0]
    J  = sparse([1, 2], [1, 2], [0.0, 2.0], 2, 2)
    dx = zeros(2)
    solve! = BatchSolve.make_linear_solver(nothing, reshape(y, 2, 1), reshape(zeros(2), 2, 1), 1)
    solve!(dx, J, -y)
    @test isnan(dx[1])
    @test dx[2] ≈ -1.0
end

@testset "50. Singular J in batchdim=2 → NaN for that lane only" begin
    y  = [1.0; 2.0]
    J  = sparse([1, 2], [1, 2], [0.0, 2.0], 2, 2)
    dx = zeros(2)
    solve! = BatchSolve.make_linear_solver(nothing, reshape(y, 1, 2), reshape(zeros(2), 1, 2), 2)
    solve!(dx, J, -y)
    @test isnan(dx[1])
    @test dx[2] ≈ -1.0
end

# ===========================================================================
# Bonus
# ===========================================================================

@testset "B1. Direct val_and_jac! interface" begin
    vj!(y, J, x) = (y[1] = x[1] - 3.0; J[1,1] = 1.0)
    y = [0.0]; J = zeros(1,1); x = [0.0]
    sol = newton!(vj!, y, J, x)
    @test sol.retcode == RETCODE_SUCCESS
    @test sol.u[1] ≈ 3.0
end

@testset "B2. iters <= maxiter for all lanes, batchdim=1" begin
    cs = rand(MersenneTwister(5), 50) .+ 1.0
    f!(y,x) = (y .= x .- cs)
    x = zeros(50); y = x .- cs
    sol = newton!(f!, y, x; batchdim=1, maxiter=100)
    @test all(sol.iters .<= 100)
end

@testset "B3. Float32 batch preserves type, batchdim=1" begin
    cs = Float32.(collect(1.0:10.0))
    f!(y,x) = (y .= x .- cs)
    x = zeros(Float32, 10); y = x .- cs
    sol = newton!(f!, y, x; batchdim=1)
    @test eltype(sol.u) == Float32
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test sol.u ≈ cs
end

@testset "B4. Residual near zero at solution, 2D batch batchdim=1" begin
    P = rand(MersenneTwister(42), 100, 2)
    f!(y,x) = (y[:,1] .= 2.0 .* x[:,1] .- P[:,1]; y[:,2] .= 3.0 .* x[:,2] .- P[:,2])
    x = zeros(100, 2); y = similar(x); f!(y, x)
    sol = newton!(f!, y, x; batchdim=1)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    res = similar(sol.u); f!(res, sol.u)
    @test maximum(abs.(res)) < 1e-8
end

@testset "B5. Newton converges in < 15 iters for smooth scalar problem" begin
    f!(y,x) = (y[1] = x[1]^5 - 3.0)
    x = [1.5]; y = [x[1]^5 - 3.0]
    sol = newton!(f!, y, x)
    @test sol.retcode == RETCODE_SUCCESS
    @test sol.iters < 15
    @test sol.u[1] ≈ 3.0^(1/5)
end

# ===========================================================================
# Non-square batched Newton (ny ≠ nx, multiple lanes)
# These cover the batchdim=1 ylen-vs-xlen solver bug (square: ylen==xlen so
# the bug was invisible) and verify that overdetermined systems with an exact
# root converge correctly.
# ===========================================================================

@testset "NS1. Non-square batchdim=1: ny=2, nx=1, nlanes=3 (overdetermined)" begin
    # Per-lane: f([x]) = [x-c, 2x-2c]. Root at x=c (both eqs zero there).
    # J=[1;2], pseudoinverse step = x-c → converges in 1 iteration.
    cs = [1.0, 2.0, 3.0]
    f!(y, x) = (y[:,1] .= x[:,1] .- cs; y[:,2] .= 2 .* x[:,1] .- 2 .* cs)
    x = zeros(3, 1); y = zeros(3, 2); f!(y, x)
    sol = newton!(f!, y, x; batchdim=1)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test sol.u ≈ reshape(cs, 3, 1)
end

@testset "NS2. Non-square batchdim=1: ny=3, nx=2, nlanes=4 (overdetermined)" begin
    # Per-lane: f([x1,x2]) = [x1-a, x2-b, x1+x2-(a+b)]. Root at [a,b].
    # J=[1 0; 0 1; 1 1] has full column rank → pseudoinverse step exact.
    rng = MersenneTwister(501)
    as = rand(rng, 4); bs = rand(rng, 4)
    f!(y, x) = (
        y[:,1] .= x[:,1] .- as;
        y[:,2] .= x[:,2] .- bs;
        y[:,3] .= x[:,1] .+ x[:,2] .- (as .+ bs)
    )
    x = zeros(4, 2); y = zeros(4, 3); f!(y, x)
    sol = newton!(f!, y, x; batchdim=1)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test sol.u[:,1] ≈ as
    @test sol.u[:,2] ≈ bs
end

@testset "NS3. Non-square batchdim=2: ny=2, nx=1, nlanes=3 (overdetermined)" begin
    cs = reshape([1.0, 2.0, 3.0], 1, 3)
    f!(y, x) = (y[1:1,:] .= x .- cs; y[2:2,:] .= 2 .* x .- 2 .* cs)
    x = zeros(1, 3); y = zeros(2, 3); f!(y, x)
    sol = newton!(f!, y, x; batchdim=2)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test sol.u ≈ cs
end

@testset "NS4. Non-square batchdim=2: ny=3, nx=2, nlanes=4 (overdetermined)" begin
    rng = MersenneTwister(504)
    as = rand(rng, 1, 4); bs = rand(rng, 1, 4)
    f!(y, x) = (
        y[1:1,:] .= x[1:1,:] .- as;
        y[2:2,:] .= x[2:2,:] .- bs;
        y[3:3,:] .= x[1:1,:] .+ x[2:2,:] .- (as .+ bs)
    )
    x = zeros(2, 4); y = zeros(3, 4); f!(y, x)
    sol = newton!(f!, y, x; batchdim=2)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test sol.u[1:1,:] ≈ as
    @test sol.u[2:2,:] ≈ bs
end

@testset "NS5. Non-square batchdim=1: retcode/iters shape (ny=2, nx=1, nlanes=5)" begin
    cs = ones(5)
    f!(y, x) = (y[:,1] .= x[:,1] .- cs; y[:,2] .= 2 .* x[:,1] .- 2 .* cs)
    x = zeros(5, 1); y = zeros(5, 2); f!(y, x)
    sol = newton!(f!, y, x; batchdim=1)
    @test size(sol.retcode) == (5, 1)
    @test size(sol.iters)   == (5, 1)
    @test all(sol.retcode .== RETCODE_SUCCESS)
end

@testset "NS6. Non-square batchdim=2: retcode/iters shape (ny=3, nx=2, nlanes=6)" begin
    rng = MersenneTwister(506)
    as = rand(rng, 1, 6); bs = rand(rng, 1, 6)
    f!(y, x) = (
        y[1:1,:] .= x[1:1,:] .- as;
        y[2:2,:] .= x[2:2,:] .- bs;
        y[3:3,:] .= x[1:1,:] .+ x[2:2,:] .- (as .+ bs)
    )
    x = zeros(2, 6); y = zeros(3, 6); f!(y, x)
    sol = newton!(f!, y, x; batchdim=2)
    @test size(sol.retcode) == (1, 6)
    @test size(sol.iters)   == (1, 6)
    @test all(sol.retcode .== RETCODE_SUCCESS)
end

@testset "NS7. Non-square batchdim=1 with Context: ny=2, nx=1, nlanes=3" begin
    # Uses newton's context path to exercise AutoBatch+AutoFiniteDiff with non-square
    cs = [1.0, 2.0, 3.0]
    scale = 2.0
    f!(y, x, s) = (y[:,1] .= s .* x[:,1] .- s .* cs; y[:,2] .= x[:,1] .- cs)
    x = zeros(3, 1); y = zeros(3, 2); f!(y, x, scale)
    sol = newton!(f!, y, x, Constant(scale); batchdim=1)
    @test all(sol.retcode .== RETCODE_SUCCESS)
    @test sol.u ≈ reshape(cs, 3, 1)
end

@testset "B6. Batch: solution independent of lane ordering, batchdim=1" begin
    n    = 30
    cs   = rand(MersenneTwister(77), n) .* 5
    perm = randperm(MersenneTwister(77), n)
    f1!(y,x) = (y .= x .- cs)
    f2!(y,x) = (y .= x .- cs[perm])
    x1 = zeros(n); y1 = x1 .- cs
    x2 = zeros(n); y2 = x2 .- cs[perm]
    sol1 = newton!(f1!, y1, x1; batchdim=1)
    sol2 = newton!(f2!, y2, x2; batchdim=1)
    @test sol1.u ≈ sol2.u[invperm(perm)]
end
@testset "Initial residual and Jacobian (initial)" begin
    # Given the residual and the Jacobian at the start, newton! skips their evaluation and
    # takes the same steps
    f!(y, x) = (y .= [x[1]^2 + x[2] - 3, x[1] - x[2]^2 + 1]; y)
    njac = Ref(0)
    vj!(y, J, x) = (njac[] += 1; f!(y, x); J .= [2x[1] 1.0; 1.0 -2x[2]]; nothing)
    x0 = [1.5, 0.5]
    y0, J0 = zeros(2), zeros(2, 2)
    vj!(y0, J0, x0)
    njac[] = 0
    base = newton!(vj!, zeros(2), zeros(2, 2), copy(x0))
    nbase = njac[]
    njac[] = 0
    out = newton!(vj!, zeros(2), zeros(2, 2), copy(x0); initial=(y0, J0))
    @test out.u == base.u && out.f == base.f && out.iters == base.iters
    @test njac[] == nbase - 1
    # The automatic-differentiation form, unbatched and batched (sparse Jacobian): the initial
    # evaluation of a run without iterations, then the same iterates
    sol0 = newton!(f!, zeros(2), copy(x0); maxiter=0)
    base = newton!(f!, zeros(2), copy(x0))
    out = newton!(f!, zeros(2), copy(x0); initial=(copy(sol0.f), copy(sol0.jac)))
    @test out.u == base.u && out.iters == base.iters
    p = collect(range(1.0, 4.0; length=6))
    g!(y, x) = (y .= x.^2 .- p; y)
    xb = fill(1.0, 6)
    sol0 = newton!(g!, zeros(6), copy(xb); batchdim=1, maxiter=0)
    base = newton!(g!, zeros(6), copy(xb); batchdim=1)
    out = newton!(g!, zeros(6), copy(xb); batchdim=1, initial=(copy(sol0.f), copy(sol0.jac)))
    @test out.u == base.u && out.iters == base.iters && all(out.retcode .== RETCODE_SUCCESS)
end

@testset "Convergence at round-off (stalltol)" begin
    # In Float32 the residual of x^2 - c cannot reach abstol = 1e-13: Newton stops where the
    # residual no longer decreases and returns the iterate with the smaller residual. Without
    # the rule (stalltol = 0) it runs to maxiter
    f!(y, x) = (y .= x.^2 .- 2f0; y)
    sol = newton!(f!, zeros(Float32, 1), [1f0]; abstol=1e-13, reltol=0)
    @test sol.retcode == RETCODE_SUCCESS && sol.iters < 10
    @test abs(sol.u[1] - sqrt(2f0)) <= eps(sqrt(2f0))
    @test sol.f[1] == sol.u[1]^2 - 2f0
    sol0 = newton!(f!, zeros(Float32, 1), [1f0]; abstol=1e-13, reltol=0, stalltol=0)
    @test sol0.retcode == RETCODE_MAXITER
    # Batched: each lane stops at its own round-off
    p = Float32.(range(2, 5; length=6))
    g!(y, x) = (y .= x.^2 .- p; y)
    solb = newton!(g!, zeros(Float32, 6), ones(Float32, 6); batchdim=1, abstol=1e-13, reltol=0)
    @test all(solb.retcode .== RETCODE_SUCCESS) && all(solb.iters .< 10)
    @test all(abs.(solb.u .- sqrt.(p)) .<= eps.(sqrt.(p)))
    @test solb.f == solb.u.^2 .- p
    solb0 = newton!(g!, zeros(Float32, 6), ones(Float32, 6); batchdim=1, abstol=1e-13, reltol=0,
                    stalltol=0)
    @test count(solb0.retcode .== RETCODE_MAXITER) == count(!iszero, solb.f)
end
