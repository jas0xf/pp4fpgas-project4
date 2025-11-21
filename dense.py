# dense.py -*- Python -*-
import numpy as np
import sys
import os
import time

import aie.iron as iron
from aie.iron import ExternalFunction, jit
from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.placers import SequentialPlacer
from aie.iron.controlflow import range_
from aie.helpers.taplib import TensorAccessPattern, TensorTiler2D
from aie.utils.config import cxx_header_path

@iron.jit(is_placed=False)
def dense(input0, input1, output):
    # Tile sizes matching the kernel
    m, k, n = 64, 64, 64 
    r, s, t = 2, 8, 8     

    element_type = output.dtype

    # --- FIX: Use square brackets [] for np.dtype ---
    A_ty = np.ndarray[(m, k), np.dtype[element_type]]
    B_ty = np.ndarray[(k, n), np.dtype[element_type]]
    C_ty = np.ndarray[(m, n), np.dtype[element_type]]

    # --- Data Movement Setup ---
    fifo_A_L3L2 = ObjectFifo(A_ty, name="A_L3L2")
    tap_A_L2L1 = TensorTiler2D.group_tiler((m, k), (r, s), (m // r, k // s))[0]
    fifo_A_L2L1 = fifo_A_L3L2.cons().forward(dims_to_stream=tap_A_L2L1.transformation_dims, name="A_L2L1")

    fifo_B_L3L2 = ObjectFifo(B_ty, name="B_L3L2")
    tap_B_L2L1 = TensorTiler2D.group_tiler((k, n), (s, t), (k // s, n // t))[0]
    fifo_B_L2L1 = fifo_B_L3L2.cons().forward(dims_to_stream=tap_B_L2L1.transformation_dims, name="B_L2L1")

    fifo_C_L1L2 = ObjectFifo(C_ty, name="C_L1L2")
    tap_C_L1L2 = TensorAccessPattern(
        tensor_dims=(m, n),
        offset=0,
        sizes=[m // r, r, n // t, t],
        strides=[r * n, t, r * t, 1],
    )
    fifo_C_L2L3 = fifo_C_L1L2.cons().forward(dims_to_stream=tap_C_L1L2.transformation_dims, name="C_L2L3")

    # --- Kernel Definition ---
    # Linking to the C++ file we created
    dense_kernel = ExternalFunction(
        "dense",
        source_file=os.path.join(os.path.dirname(__file__), "dense.cc"),
        arg_types=[A_ty, B_ty, C_ty],
        include_dirs=[cxx_header_path()],
    )

    # --- AIE Core Logic ---
    def core_fn(of_a, of_b, of_c, dense_func):
        for _ in range_(1):
            elem_out = of_c.acquire(1)
            # Initialize output buffer to 0
            for i in range_(m):
                for j in range_(n):
                    elem_out[i, j] = 0
            
            # Perform computation
            for _ in range_(1):
                elem_in_a = of_a.acquire(1)
                elem_in_b = of_b.acquire(1)
                dense_func(elem_in_a, elem_in_b, elem_out)
                of_a.release(1)
                of_b.release(1)
            of_c.release(1)

    worker = Worker(core_fn, [fifo_A_L2L1.cons(), fifo_B_L2L1.cons(), fifo_C_L1L2.prod(), dense_kernel])

    # --- Runtime Taps ---
    a_tap = TensorTiler2D.group_tiler((m, k), (m, k), (1, 1))[0]
    b_tap = TensorTiler2D.group_tiler((k, n), (k, n), (1, 1))[0]
    c_tap = TensorTiler2D.group_tiler((m, n), (m, n), (1, 1))[0]

    rt = Runtime()
    with rt.sequence(A_ty, B_ty, C_ty) as (A, B, C):
        rt.start(worker)
        tg = rt.task_group()
        rt.fill(fifo_A_L3L2.prod(), A, tap=a_tap, task_group=tg)
        rt.fill(fifo_B_L3L2.prod(), B, tap=b_tap, task_group=tg)
        rt.drain(fifo_C_L2L3.cons(), C, tap=c_tap, task_group=tg, wait=True)
        rt.finish_task_group(tg)

    my_program = Program(iron.get_current_device(), rt)
    return my_program.resolve_program(SequentialPlacer())


def main():
# Dimensions
    m, k, n = 64, 64, 64
    element_type = np.int8

    input0 = iron.randint(-1, 2, (m, k), dtype=element_type, device="npu")
    input1 = iron.randint(-1, 2, (k, n), dtype=element_type, device="npu")
    output = iron.zeros((m, n), dtype=element_type, device="npu")

    # Reference Calculation
    ref_matmul = np.matmul(input0.numpy().astype(np.int32), input1.numpy().astype(np.int32))
    ref_relu = np.maximum(ref_matmul, 0)
    ref_vec = ref_relu.astype(np.int8)

    print("Running Dense Layer (ReLU)...")

    # Warmup
    dense(input0, input1, output)

    # Benchmark Run
    output.fill_(0)
    t0 = time.perf_counter()
    dense(input0, input1, output)
    t1 = time.perf_counter()

    duration = t1 - t0
    # Operations: 2 * m * k * n
    gops = (2 * m * k * n) / duration / 1e9

    print(f"Execution Time: {duration:.6f} s")
    print(f"Performance:    {gops:.6f} GOPS")

    # Verify
    out_flat = output.numpy().flatten()
    ref_flat = ref_vec.flatten()
    
    e = np.equal(ref_flat, out_flat)
    errors = np.size(e) - np.count_nonzero(e)
    
    if not errors:
        print("\nPASS!\n")
        sys.exit(0)
    else:
        print("\nError count: ", errors)
        sys.exit(1)


if __name__ == "__main__":
    main()