module BatchSolveMetalExt
using Metal
import KernelAbstractions as KA
import BatchSolve: make_linear_solver

# Metal has no (batched) linear solvers: b is copied to the CPU, the systems are solved there with
# the CPU solver, and the solution is copied back into x. The Jacobian of the batched AD is
# already a CPU SparseMatrixCSC; a dense one (batchdim = nothing) on the GPU is copied too
function make_linear_solver(device::MetalBackend, _b, _x, batchdim)
  _bc = Array(_b)
  _xc = Array(_x)
  _solver = make_linear_solver(KA.CPU(), _bc, _xc, batchdim)
  let bc=_bc, xc=_xc, solver=_solver
    return (x, A, b) -> begin
      copyto!(bc, b)
      solver(xc, A isa MtlArray ? Array(A) : A, bc)
      copyto!(x, xc)
      return x
    end
  end
end

end
