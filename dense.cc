#include <aie_api/aie.hpp>
#include <aie_kernels/aie_kernel_utils.h>
#define DTYPE int8

// Tile dimensions match the Python configuration
constexpr unsigned m = 64;
constexpr unsigned k = 64;
constexpr unsigned n = 64;
constexpr unsigned r = 2;
constexpr unsigned s = 8;
constexpr unsigned t = 8;

using MMUL = aie::mmul<r, s, t, DTYPE, DTYPE>;

extern "C" {

// Implement Y = ReLU(X @ W)
void dense(const DTYPE *__restrict X, const DTYPE *__restrict W, DTYPE *__restrict Y) {
  
  // FIX: Define variables BEFORE the pipeline pragmas
  // Create a vector of zeros for ReLU: max(x, 0)
  auto zeros = aie::zeros<DTYPE, MMUL::size_C>();

  // These macros must be immediately followed by the 'for' loop
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(4)
  for (unsigned row = 0; row < m / r; row += 2) {
    for (unsigned col = 0; col < n / t; col += 2) {

      // Pointers for X (A) and W (B)
      const DTYPE *__restrict X0_ptr = X + ((row + 0) * (k / s) + 0) * MMUL::size_A;
      const DTYPE *__restrict X1_ptr = X + ((row + 1) * (k / s) + 0) * MMUL::size_A;
      const DTYPE *__restrict W0_ptr = W + (0 * (n / t) + (col + 0)) * MMUL::size_B;
      const DTYPE *__restrict W1_ptr = W + (0 * (n / t) + (col + 1)) * MMUL::size_B;

      // Load existing accumulator values (Y)
      const aie::vector<DTYPE, MMUL::size_C> Y00_in = aie::load_v<MMUL::size_C>(Y + ((row + 0) * (n / t) + (col + 0)) * MMUL::size_C);
      const aie::vector<DTYPE, MMUL::size_C> Y01_in = aie::load_v<MMUL::size_C>(Y + ((row + 0) * (n / t) + (col + 1)) * MMUL::size_C);
      const aie::vector<DTYPE, MMUL::size_C> Y10_in = aie::load_v<MMUL::size_C>(Y + ((row + 1) * (n / t) + (col + 0)) * MMUL::size_C);
      const aie::vector<DTYPE, MMUL::size_C> Y11_in = aie::load_v<MMUL::size_C>(Y + ((row + 1) * (n / t) + (col + 1)) * MMUL::size_C);

      MMUL acc00(Y00_in);
      MMUL acc01(Y01_in);
      MMUL acc10(Y10_in);
      MMUL acc11(Y11_in);

      // Compute the Matrix Multiplication
      for (unsigned i = 0; i < k / s; i += 1, X0_ptr += MMUL::size_A,
                    X1_ptr += MMUL::size_A, W0_ptr += (n / t) * MMUL::size_B,
                    W1_ptr += (n / t) * MMUL::size_B) {
        const aie::vector<DTYPE, MMUL::size_A> x0 = aie::load_v<MMUL::size_A>(X0_ptr);
        const aie::vector<DTYPE, MMUL::size_A> x1 = aie::load_v<MMUL::size_A>(X1_ptr);
        const aie::vector<DTYPE, MMUL::size_B> w0 = aie::load_v<MMUL::size_B>(W0_ptr);
        const aie::vector<DTYPE, MMUL::size_B> w1 = aie::load_v<MMUL::size_B>(W1_ptr);
        acc00.mac(x0, w0);
        acc01.mac(x0, w1);
        acc10.mac(x1, w0);
        acc11.mac(x1, w1);
      }

      // Convert accumulators back to standard vectors
      auto v00 = acc00.template to_vector<DTYPE>();
      auto v01 = acc01.template to_vector<DTYPE>();
      auto v10 = acc10.template to_vector<DTYPE>();
      auto v11 = acc11.template to_vector<DTYPE>();

      // --- APPLY RELU HERE ---
      // Y = max(Y, 0)
      v00 = aie::max(v00, zeros);
      v01 = aie::max(v01, zeros);
      v10 = aie::max(v10, zeros);
      v11 = aie::max(v11, zeros);

      // Store results
      aie::store_v(Y + ((row + 0) * (n / t) + (col + 0)) * MMUL::size_C, v00);
      aie::store_v(Y + ((row + 0) * (n / t) + (col + 1)) * MMUL::size_C, v01);
      aie::store_v(Y + ((row + 1) * (n / t) + (col + 0)) * MMUL::size_C, v10);
      aie::store_v(Y + ((row + 1) * (n / t) + (col + 1)) * MMUL::size_C, v11);
    }
  }
}

}