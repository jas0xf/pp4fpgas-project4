# passthrough_two_tiles.py -*- Python -*-
import sys
import time
import numpy as np

from aie.iron import Program, Runtime, Worker, ObjectFifo
from aie.iron.placers import SequentialPlacer
from aie.iron.controlflow import range_
import aie.iron as iron

# This function defines the Two-Tile Hardware Design
@iron.jit(is_placed=False)
def passthrough_two_tiles(input_tensor, output_tensor):
    # 1. Setup Sizes/Types
    data_size = input_tensor.numel()
    tile_size = 1024
    iterations = data_size // tile_size

    # Use square brackets for dtype hints (Corrected for Iron)
    data_ty = np.ndarray[(data_size,), np.dtype[input_tensor.dtype]]
    tile_ty = np.ndarray[(tile_size,), np.dtype[input_tensor.dtype]]

    # 2. Define FIFOs (The Chain: In -> Mid -> Out)
    of_in  = ObjectFifo(tile_ty, name="in", depth=2)       # Host -> Tile 1
    of_mid = ObjectFifo(tile_ty, name="mid", depth=2)      # Tile 1 -> Tile 2
    of_out = ObjectFifo(tile_ty, name="out", depth=2)      # Tile 2 -> Host

    # 3. Kernel 1: Copy In -> Mid
    def core_fn_1(p_in, p_mid):
        for _ in range_(iterations):
            elem_in = p_in.acquire(1)
            elem_mid = p_mid.acquire(1)
            for i in range_(tile_size):
                elem_mid[i] = elem_in[i]
            p_in.release(1)
            p_mid.release(1)

    # 4. Kernel 2: Copy Mid -> Out
    def core_fn_2(p_mid, p_out):
        for _ in range_(iterations):
            elem_mid = p_mid.acquire(1)
            elem_out = p_out.acquire(1)
            for i in range_(tile_size):
                elem_out[i] = elem_mid[i]
            p_mid.release(1)
            p_out.release(1)

    # 5. Workers (Assign to separate tiles)
    worker1 = Worker(core_fn_1, [of_in.cons(), of_mid.prod()])
    worker2 = Worker(core_fn_2, [of_mid.cons(), of_out.prod()])

    # 6. Runtime Sequence
    rt = Runtime()
    with rt.sequence(data_ty, data_ty) as (a_in, c_out):
        rt.start(worker1, worker2)
        rt.fill(of_in.prod(), a_in)
        rt.drain(of_out.cons(), c_out, wait=True)

    return Program(iron.get_current_device(), rt).resolve_program(SequentialPlacer())

# This main function runs the benchmark
def main():
    # Configuration
    data_size = 1024 * 1024 # 1 Million elements
    element_type = np.int32

    # Initialize Data
    input_data = iron.arange(data_size, dtype=element_type, device="npu")
    output_data = iron.zeros(data_size, dtype=element_type, device="npu")

    print(f"Running Two-Tile Passthrough (Size: {data_size})...")

    # Warmup (compile overhead)
    output_data.fill_(0)
    passthrough_two_tiles(input_data, output_data)

    # Benchmark Run
    output_data.fill_(0)
    start_time = time.perf_counter()
    passthrough_two_tiles(input_data, output_data)
    end_time = time.perf_counter()
    
    duration = end_time - start_time
    throughput = (data_size * 4 / 1e6) / duration  # MB/s

    # Verification
    if not np.array_equal(input_data.numpy(), output_data.numpy()):
        print("FAILED: Output does not match input.")
        sys.exit(1)

    print(f"PASS! Time: {duration:.6f}s | Throughput: {throughput:.2f} MB/s")

if __name__ == "__main__":
    main()