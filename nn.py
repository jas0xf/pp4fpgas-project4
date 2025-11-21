# nn.py -*- Python -*-
import sys, os
import time
import numpy as np
import aie.iron as iron
from aie.iron import ExternalFunction, Program, Runtime, Worker, ObjectFifo
from aie.iron.placers import SequentialPlacer
from aie.iron.controlflow import range_
from aie.helpers.taplib import TensorAccessPattern, TensorTiler2D
from aie.utils.config import cxx_header_path


@iron.jit(is_placed=False)
def chain_two_tiles(X, W1, W2, Y2_out):
    # sizes must match your dense.cc
    m = k = n = 64
    r, s, t = 2, 8, 8
    dt = Y2_out.dtype

    # FIX: Use square brackets [] for types
    A_ty  = np.ndarray[(m, k), np.dtype[dt]]   # X
    W1_ty = np.ndarray[(k, n), np.dtype[dt]]   # W1
    Y1_ty = np.ndarray[(m, n), np.dtype[dt]]   # Y1 (A->B bridge)
    W2_ty = np.ndarray[(n, n), np.dtype[dt]]   # W2
    Y2_ty = np.ndarray[(m, n), np.dtype[dt]]   # Y2

    # -------- DDR -> A (Tile A inputs) --------
    of_X_DDR = iron.ObjectFifo(A_ty, name="X_DDR")
    # [BLANK FILLED]: Tile X (m,k) -> (r,s)
    tap_X_to_A = TensorTiler2D.group_tiler((m, k), (r, s), (m // r, k // s))[0]
    of_X_to_A = of_X_DDR.cons().forward(dims_to_stream=tap_X_to_A.transformation_dims, name="X_to_A")

    of_W1_DDR = iron.ObjectFifo(W1_ty, name="W1_DDR")
    # [BLANK FILLED]: Tile W1 (k,n) -> (s,t)
    tap_W1_to_A = TensorTiler2D.group_tiler((k, n), (s, t), (k // s, n // t))[0]
    of_W1_to_A = of_W1_DDR.cons().forward(dims_to_stream=tap_W1_to_A.transformation_dims, name="W1_to_A")

    # -------- A -> B --------
    of_Y1_A_to_B = iron.ObjectFifo(Y1_ty, name="Y1_A_to_B")

    # -------- DDR -> B (Tile B W2 input) --------
    of_W2_DDR = iron.ObjectFifo(W2_ty, name="W2_DDR")
    # [BLANK FILLED]: Tile W2 (n,n) -> (s,t)
    tap_W2_to_B = TensorTiler2D.group_tiler((n, n), (s, t), (n // s, n // t))[0]
    of_W2_to_B = of_W2_DDR.cons().forward(dims_to_stream=tap_W2_to_B.transformation_dims, name="W2_to_B")

    # -------- B -> DDR --------
    of_Y2_B = iron.ObjectFifo(Y2_ty, name="Y2_B")
    # [BLANK FILLED]: Untile Y2 (r,t) -> (m,n)
    tap_Y2_to_DDR = TensorAccessPattern(
        tensor_dims=(m, n),
        offset=0,
        sizes=[m // r, r, n // t, t],
        strides=[r * n, t, r * t, 1],
    )
    of_Y2_to_DDR = of_Y2_B.cons().forward(dims_to_stream=tap_Y2_to_DDR.transformation_dims, name="Y2_to_DDR")

    # kernel used by both tiles
    dense = ExternalFunction(
        "dense",
        source_file=os.path.join(os.path.dirname(__file__), "dense.cc"),
        arg_types=[A_ty, W1_ty, Y1_ty],
        include_dirs=[cxx_header_path()],
    )

    def mm(of_a, of_b, of_c, fn):  # one m*n tile
        c = of_c.acquire(1)
        for i in range_(m):
            for j in range_(n):
                c[i, j] = 0
        a = of_a.acquire(1)
        b = of_b.acquire(1)
        fn(a, b, c)
        of_a.release(1); of_b.release(1); of_c.release(1)

    # tiles [BLANKS FILLED]
    # Tile A connects to X, W1, and outputs to Y1_FIFO
    tile_A = Worker(mm, [of_X_to_A.cons(), of_W1_to_A.cons(), of_Y1_A_to_B.prod(), dense])
    # Tile B connects to Y1_FIFO, W2, and outputs to Y2_FIFO
    tile_B = Worker(mm, [of_Y1_A_to_B.cons(), of_W2_to_B.cons(), of_Y2_B.prod(), dense])

    # runtime: DDR->A, DDR->A, DDR->B, B->DDR
    tap_A_DDR  = TensorTiler2D.group_tiler((m, k), (m, k), (1, 1))[0]
    tap_W1_DDR = TensorTiler2D.group_tiler((k, n), (k, n), (1, 1))[0]
    tap_W2_DDR = TensorTiler2D.group_tiler((n, n), (n, n), (1, 1))[0]
    tap_Y2_DDR = TensorTiler2D.group_tiler((m, n), (m, n), (1, 1))[0]

    rt = Runtime()
    with rt.sequence(A_ty, W1_ty, W2_ty, Y2_ty) as (A_buf, W1_buf, W2_buf, Y2_buf):
        rt.start(tile_A, tile_B)
        tg = rt.task_group()
                
        rt.fill(of_X_DDR.prod(),  A_buf,  tap=tap_A_DDR,  task_group=tg)   # DDR->A
        rt.fill(of_W1_DDR.prod(), W1_buf, tap=tap_W1_DDR, task_group=tg)   # DDR->A
        rt.fill(of_W2_DDR.prod(), W2_buf, tap=tap_W2_DDR, task_group=tg)   # DDR->B
        rt.drain(of_Y2_to_DDR.cons(), Y2_buf, tap=tap_Y2_DDR, task_group=tg, wait=True)  # B->DDR
        
        rt.finish_task_group(tg)

    return Program(iron.get_current_device(), rt).resolve_program(SequentialPlacer())


def main():
    m = k = n = 64
    dtype = np.int8

    # Use small inputs (-1, 0, 1) to prevent int8 overflow during verification
    X  = iron.randint(-1, 2, (m, k), dtype=dtype, device="npu")
    W1 = iron.randint(-1, 2, (k, n), dtype=dtype, device="npu")
    W2 = iron.randint(-1, 2, (n, n), dtype=dtype, device="npu")
    Y2 = iron.zeros(m * n, dtype=dtype, device="npu")

    # Reference Calculation
    dense_1 = X.numpy().astype(np.int32) @ W1.numpy().astype(np.int32)
    relu_1 = np.maximum(dense_1, 0).astype(np.int8)
    
    dense_2 = relu_1.astype(np.int32) @ W2.numpy().astype(np.int32)
    relu_2 = np.maximum(dense_2, 0)
    ref = relu_2.astype(np.int8)

    # Benchmark Run
    print("Running Two-Layer NN Benchmark...")
    
    # Warmup
    chain_two_tiles(X, W1, W2, Y2)
    
    # Benchmark
    Y2.fill_(0)
    t0 = time.perf_counter()
    chain_two_tiles(X, W1, W2, Y2)
    t1 = time.perf_counter()
    
    duration = t1 - t0
    
    # Calculate GOPS
    # Layer 1 Ops: 2 * m * k * n
    # Layer 2 Ops: 2 * m * n * n (Since Y1 is m*n and W2 is n*n)
    total_ops = (2 * m * k * n) + (2 * m * n * n)
    gops = (total_ops / duration) / 1e9

    print(f"Execution Time: {duration:.6f} s")
    print(f"Performance:    {gops:.6f} GOPS")

    # Verification
    got = Y2.numpy().reshape(m, n)
    bad = (ref != got)
    errors = int(bad.sum())
    if errors:
        idx = np.argwhere(bad)[:5]
        print(f"FAILED — mismatches: {errors}/{m*n}")
        for r, c in idx:
            print(f"  (r={r}, c={c}) ref={int(ref[r,c])} got={int(got[r,c])}")
        sys.exit(1)

    print("\nPASSED\n")
    sys.exit(0)


if __name__ == "__main__":
    main()