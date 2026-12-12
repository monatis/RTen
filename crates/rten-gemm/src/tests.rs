use std::error::Error;
use std::time::Instant;

use rten_base::num::AsUsize;
use rten_bench::run_bench;
use rten_tensor::prelude::*;
use rten_tensor::rng::XorShiftRng;
use rten_tensor::test_util::{ApproxEq, expect_equal};
use rten_tensor::{Matrix, MatrixLayout, MatrixMut, NdTensor, NdTensorView, RandomSource};
use rten_testing::TestCases;

use super::{
    BiasVector, BlockQuantizedMatrix, ColOffsets, F32KernelType, GemmError, GemmExecutor, GemmInT,
    GemmInputA, GemmInputB, GemmOptions, GemmOutT, Im2Col, QuantParams, ReducedRangeRng,
    RowOffsets, WithKernel,
};

/// Scale a possibly non-float value by a float.
///
/// Used for scaling by alpha in `C = alpha * AB + beta * C`.
trait MulFloat {
    fn mul_float(self, scale: f32) -> Self;
}

impl MulFloat for f32 {
    fn mul_float(self, scale: f32) -> Self {
        self * scale
    }
}

impl MulFloat for i32 {
    fn mul_float(self, scale: f32) -> Self {
        (self as f32 * scale) as Self
    }
}

/// Type that can be used as the output for the reference GEMM
/// implementation.
trait RefGemmOutT<LhsT, RhsT>:
    Default
    + GemmOutT
    + From<LhsT>
    + From<RhsT>
    + MulFloat
    + ApproxEq
    + std::fmt::Debug
    + std::ops::Sub<Output = Self>
{
}

impl<LhsT, RhsT> RefGemmOutT<LhsT, RhsT> for f32
where
    f32: From<LhsT>,
    f32: From<RhsT>,
{
}

impl<LhsT, RhsT> RefGemmOutT<LhsT, RhsT> for i32
where
    i32: From<LhsT>,
    i32: From<RhsT>,
{
}

#[derive(Clone)]
struct GemmOpts<'a, LhsT, RhsT, OutT> {
    alpha: f32,
    beta: OutT,
    bias: Option<BiasVector<'a, OutT>>,
    a_quant: Option<QuantParams<'a, LhsT>>,
    b_quant: Option<QuantParams<'a, RhsT>>,
}

impl<LhsT, RhsT, OutT: GemmOutT> Default for GemmOpts<'_, LhsT, RhsT, OutT> {
    fn default() -> Self {
        GemmOpts {
            alpha: 1.,
            beta: OutT::zero(),
            bias: None,
            a_quant: None,
            b_quant: None,
        }
    }
}

/// Reference implementation. This should produce the same results as the
/// optimized GEMM, but small numerical differences will appear in problems
/// with a large K dimension, due to the different ordering of
/// floating-point operations.
fn reference_gemm<LhsT, RhsT, OutT>(
    mut output: MatrixMut<OutT>,
    a: Matrix<LhsT>,
    b: Matrix<RhsT>,
    opts: Option<GemmOpts<LhsT, RhsT, OutT>>,
) where
    LhsT: GemmInT,
    RhsT: GemmInT,
    OutT: RefGemmOutT<LhsT, RhsT>,
{
    let GemmOpts {
        alpha,
        beta,
        bias,
        a_quant,
        b_quant,
    } = opts.unwrap_or_default();

    for r in 0..a.rows() {
        let a_zero = a_quant
            .as_ref()
            .map(|aq| OutT::from(aq.zero_point[r]))
            .unwrap_or(OutT::zero());
        for c in 0..b.cols() {
            let b_zero = b_quant
                .as_ref()
                .map(|bq| OutT::from(bq.zero_point[c]))
                .unwrap_or(OutT::zero());

            let mut accum = OutT::zero();
            for k in 0..a.cols() {
                let a_el = OutT::from(a[[r, k]]) - a_zero;
                let b_el = OutT::from(b[[k, c]]) - b_zero;
                accum = accum + a_el * b_el;
            }
            let bias = match bias {
                Some(BiasVector::Row(b)) => b[c],
                Some(BiasVector::Column(b)) => b[r],
                None => OutT::zero(),
            };
            output[[r, c]] = accum.mul_float(alpha) + beta * output[[r, c]] + bias;
        }
    }
}

fn reference_matmul<LhsT, RhsT, OutT>(
    a: Matrix<LhsT>,
    b: Matrix<RhsT>,
    opts: Option<GemmOpts<LhsT, RhsT, OutT>>,
) -> NdTensor<OutT, 2>
where
    LhsT: GemmInT,
    RhsT: GemmInT,
    OutT: RefGemmOutT<LhsT, RhsT>,
{
    if let Some(opts) = &opts {
        assert_eq!(
            opts.beta,
            OutT::zero(),
            "beta has no effect in `reference_matmul`"
        );
    }
    let mut output = NdTensor::full([a.rows(), b.cols()], OutT::zero());
    reference_gemm(output.view_mut(), a, b, opts);
    output
}

// Maximum block sizes that the GEMM implementation uses. Choosing M, N, K
// inputs larger than this will ensure that multiple blocks are used along
// that dimension.
//
// A better approach would be to make these block sizes configurable and set
// them to small values in tests, so tests can enforce the use of multiple
// blocks without needing large inputs that are slow when tests are compiled
// in debug mode.
const ROW_BLOCK_SIZE: usize = 64;
const COL_BLOCK_SIZE: usize = 1024;
const DEPTH_BLOCK_SIZE: usize = 256;

fn run_gemm<LhsT: GemmInT, RhsT: GemmInT, OutT: GemmOutT>(
    mut output: MatrixMut<OutT>,
    a: Matrix<LhsT>,
    b: Matrix<RhsT>,
    opts: Option<GemmOpts<LhsT, RhsT, OutT>>,
    gemm: Option<&GemmExecutor<LhsT, RhsT, OutT>>,
) -> super::GemmResult
where
    GemmExecutor<LhsT, RhsT, OutT>: Default,
{
    let default_gemm = GemmExecutor::default();
    let gemm = gemm.unwrap_or(&default_gemm);
    let GemmOpts {
        alpha,
        beta,
        bias,
        a_quant,
        b_quant,
    } = opts.unwrap_or_default();

    gemm.gemm(
        output.data_mut().expect("expected contiguous input"),
        GemmInputA::Unpacked(a),
        GemmInputB::Unpacked(b),
        GemmOptions {
            alpha,
            beta,
            bias,
            a_quant,
            b_quant,
        },
    )
    .map(|_| ())
}

fn run_matmul<LhsT: GemmInT, RhsT: GemmInT, OutT: GemmOutT + Default>(
    a: Matrix<LhsT>,
    b: Matrix<RhsT>,
    opts: Option<GemmOpts<LhsT, RhsT, OutT>>,
    gemm: Option<&GemmExecutor<LhsT, RhsT, OutT>>,
) -> Result<NdTensor<OutT, 2>, GemmError>
where
    GemmExecutor<LhsT, RhsT, OutT>: Default,
{
    let mut output = NdTensor::zeros([a.rows(), b.cols()]);
    run_gemm(output.view_mut(), a, b, opts, gemm)?;
    Ok(output)
}

/// Run a matmul with the reference and real implementations and verify
/// the results match.
fn run_compare_matmul<LhsT: GemmInT, RhsT: GemmInT, OutT: RefGemmOutT<LhsT, RhsT>>(
    a: Matrix<LhsT>,
    b: Matrix<RhsT>,
    opts: Option<GemmOpts<LhsT, RhsT, OutT>>,
    gemm: Option<&GemmExecutor<LhsT, RhsT, OutT>>,
) where
    GemmExecutor<LhsT, RhsT, OutT>: Default,
{
    let result = run_matmul(a.view(), b.view(), opts.clone(), gemm).unwrap();
    let expected = reference_matmul(a.view(), b.view(), opts);
    expect_equal(&result, &expected).unwrap();
}

/// Return `GemmExecutor`s with all of the available kernels for the given
/// input and output types.
fn all_gemms<L, R, O>() -> impl Iterator<Item = GemmExecutor<L, R, O>>
where
    L: GemmInT,
    R: GemmInT,
    O: GemmOutT,
    GemmExecutor<L, R, O>: WithKernel,
{
    GemmExecutor::<L, R, O>::kernel_types()
        .into_iter()
        .filter_map(GemmExecutor::<L, R, O>::with_kernel)
}

// Simplest possible test case for easy debugging.
#[test]
fn test_simple_gemm_f32() -> Result<(), Box<dyn Error>> {
    let a = NdTensor::from_data([2, 2], vec![1., 2., 3., 4.]);
    let b = NdTensor::from_data([2, 2], vec![5., 6., 7., 8.]);
    run_compare_matmul(a.view(), b.view(), None, None);
    run_compare_matmul(
        a.view(),
        b.view(),
        None,
        Some(&GemmExecutor::<f32>::with_kernel(F32KernelType::Generic).unwrap()),
    );
    Ok(())
}

#[test]
fn test_simple_gemm_u8i8_i32() -> Result<(), Box<dyn Error>> {
    let a = NdTensor::from_data([2, 2], vec![1, 2, 3, 4]);
    let b = NdTensor::from_data([2, 2], vec![5, 6, 7, 8]);
    run_compare_matmul::<u8, i8, i32>(a.view(), b.view(), None, None);
    Ok(())
}

#[test]
fn test_gemm_input_errors() {
    #[derive(Debug)]
    struct Case {
        a: NdTensor<f32, 2>,
        b: NdTensor<f32, 2>,
        output_len: usize,
        expected: GemmError,
    }

    let cases = [
        Case {
            a: NdTensor::from([[1., 2.], [3., 4.]]),
            b: NdTensor::from([[1., 2.], [3., 4.]]),
            output_len: 2,
            expected: GemmError::OutputSizeMismatch,
        },
        Case {
            a: NdTensor::from([[1.], [2.]]),
            b: NdTensor::from([[1., 2.], [3., 4.]]),
            output_len: 4,
            expected: GemmError::KSizeMismatch,
        },
    ];

    cases.test_each(
        |Case {
             a,
             b,
             output_len,
             expected,
         }| {
            let gemm = GemmExecutor::default();
            let mut output = vec![0.; *output_len];
            let result = gemm.gemm(
                &mut output,
                GemmInputA::Unpacked(a.view()),
                GemmInputB::Unpacked(b.view()),
                GemmOptions::default(),
            );
            assert_eq!(result.as_ref(), Err(expected));
        },
    )
}

/// Test a GEMM kernel using all square matrices up to a given size, plus
/// various other "interesting" size combinations.
fn test_gemm_various_input_sizes<LhsT, RhsT, OutT>(
    gemm: Option<&GemmExecutor<LhsT, RhsT, OutT>>,
    mut lhs_gen: Option<&mut dyn FnMut() -> LhsT>,
    mut rhs_gen: Option<&mut dyn FnMut() -> RhsT>,
) -> Result<(), Box<dyn Error>>
where
    LhsT: GemmInT,
    RhsT: GemmInT,
    GemmExecutor<LhsT, RhsT, OutT>: Default,
    XorShiftRng: RandomSource<LhsT>,
    XorShiftRng: RandomSource<RhsT>,
    OutT: RefGemmOutT<LhsT, RhsT>,
{
    // "Interesting" sizes for the row, column and depth dimensions of the
    // computation. These are chosen to cover cases that are less than,
    // equal to and above the tile/block sizes which the algorithm divides
    // the problem into along each dimension.
    //
    // This also covers the case where each dimension is a vector.
    let col_steps = [0, 1, 2, 4, 5, 8, 1024, 1025];
    let depth_steps = [0, 1, 2, 20, 256, 300];
    let row_steps = [0, 1, 2, 8, 10, 16, 64, 80];

    let mut cases = Vec::new();

    // Simple cases where one dimension of the problem is varied to
    // different interesting values and other dimensions are kept small.
    for cs in col_steps {
        cases.push(([2, 2], [2, cs]));
    }
    for ds in depth_steps {
        cases.push(([2, ds], [ds, 2]));
    }
    for rs in row_steps {
        cases.push(([rs, 2], [2, 2]));
    }

    // Some simple square matrix tests of different sizes. This covers all
    // cases below a threshold, and then select sizes after that. This is
    // because larger sizes are slow in debug builds.
    for n in 1..20 {
        cases.push(([n, n], [n, n]));
    }
    for n in [30, 64, 65] {
        cases.push(([n, n], [n, n]));
    }

    let mut failures = Vec::new();
    for (lhs_size, rhs_size) in cases.iter().copied() {
        let mut rng = XorShiftRng::new(1234);
        let a = if let Some(lhs_gen) = lhs_gen.as_mut() {
            NdTensor::<LhsT, 2>::from_simple_fn(lhs_size, lhs_gen)
        } else {
            NdTensor::<LhsT, 2>::rand(lhs_size, &mut rng)
        };
        let b = if let Some(rhs_gen) = rhs_gen.as_mut() {
            NdTensor::<RhsT, 2>::from_simple_fn(rhs_size, rhs_gen)
        } else {
            NdTensor::<RhsT, 2>::rand(rhs_size, &mut rng)
        };

        let result = run_matmul(a.view(), b.view(), None, gemm).unwrap();
        let expected = reference_matmul(a.view(), b.view(), None);

        if let Err(err) = expect_equal(&result, &expected) {
            failures.push((lhs_size, rhs_size, err));
        }
    }

    if !failures.is_empty() {
        // Show which sizes had failures. Print extended details for the first
        // to show a sample of discrepancies.
        for (i, (lhs_size, rhs_size, err)) in failures.iter().enumerate() {
            if i < 3 {
                println!(
                    "GEMM output for {}x{}x{} did not match reference: {}",
                    lhs_size[0], rhs_size[1], lhs_size[1], err
                );
            } else {
                println!(
                    "GEMM output for {}x{}x{} did not match reference",
                    lhs_size[0], rhs_size[1], lhs_size[1],
                );
            }
        }

        return Err(format!(
            "GEMM output did not match reference for {} of {} cases",
            failures.len(),
            cases.len()
        )
        .into());
    }

    Ok(())
}

#[test]
fn test_gemm_f32() -> Result<(), Box<dyn Error>> {
    for gemm in all_gemms::<f32, f32, f32>() {
        test_gemm_various_input_sizes(Some(&gemm), None, None)?;
    }
    Ok(())
}

#[test]
fn test_gemm_u8i8_i32() -> Result<(), Box<dyn Error>> {
    for gemm in all_gemms::<u8, i8, i32>() {
        let mut rng = ReducedRangeRng::new(gemm.may_saturate(), 1234);
        test_gemm_various_input_sizes(Some(&gemm), None, Some(&mut || rng.next()))?;
    }
    Ok(())
}

#[test]
fn test_gemm_u8i8_i32_zero_point() {
    #[derive(Copy, Clone, Debug)]
    struct Case {
        m: usize,
        n: usize,
        k: usize,
    }

    let cases = [
        // Matrix-matrix
        Case { m: 5, n: 7, k: 10 },
        // Matrix-matrix where M and N span multiple full panels.
        Case {
            m: 20,
            n: 40,
            k: 10,
        },
        // Vector-matrix product.
        Case { m: 1, n: 5, k: 10 },
        Case { m: 1, n: 8, k: 4 },
        Case { m: 1, n: 16, k: 4 },
        // Vector-matrix product, K not a multiple of 4 (tile size used by
        // int8 dot product instructions).
        Case { m: 1, n: 1, k: 2 },
        // Vector-matrix, where n is large enough that work should be
        // divided into multiple blocks.
        Case {
            m: 1,
            n: 256,
            k: 10,
        },
    ];

    cases.test_each(|&Case { m, n, k }| {
        for gemm in all_gemms::<u8, i8, i32>() {
            let mut lhs_rng = XorShiftRng::new(1234);
            let mut rhs_rng = ReducedRangeRng::new(gemm.may_saturate(), 5678);

            let a = NdTensor::<u8, 2>::rand([m, k], &mut lhs_rng);
            let b = NdTensor::<i8, 2>::rand([k, n], &mut rhs_rng);

            let a_zero_point: Vec<_> = (0..a.rows()).map(|x| x as u8).collect();
            let b_zero_point: Vec<_> = (0..b.cols()).map(|x| x as i8).collect();
            let opts = Some(GemmOpts {
                a_quant: Some(QuantParams {
                    zero_point: &a_zero_point,
                }),
                b_quant: Some(QuantParams {
                    zero_point: &b_zero_point,
                }),
                ..Default::default()
            });
            run_compare_matmul(a.view(), b.view(), opts, Some(&gemm));
        }
    })
}

/// Run a `u8 x i8 -> i32` matmul with an unpacked and a prepacked B input and
/// check both against the reference implementation.
///
/// Unlike [`run_compare_matmul`] this returns the kernel name with the error,
/// so failures of one kernel are easy to tell apart from another's.
fn compare_int8_matmul(
    gemm: &GemmExecutor<u8, i8, i32>,
    a: Matrix<u8>,
    b: Matrix<i8>,
    a_zero: Option<&[u8]>,
    b_zero: Option<&[i8]>,
) -> Result<(), String> {
    let opts = GemmOpts {
        a_quant: a_zero.map(|zero_point| QuantParams { zero_point }),
        b_quant: b_zero.map(|zero_point| QuantParams { zero_point }),
        ..Default::default()
    };
    let expected = reference_matmul(a, b, Some(opts.clone()));
    let shape = format!("{}x{}x{}", a.rows(), b.cols(), a.cols());

    let unpacked = run_matmul(a, b, Some(opts.clone()), Some(gemm)).unwrap();
    expect_equal(&unpacked, &expected)
        .map_err(|err| format!("{} {} unpacked B: {}", gemm.kernel_name(), shape, err))?;

    let packed_b = match opts.b_quant {
        Some(quant) => gemm.prepack_b_quantized(b, quant).unwrap(),
        None => gemm.prepack_b(b),
    };
    let mut packed = NdTensor::<i32, 2>::zeros([a.rows(), b.cols()]);
    gemm.gemm(
        packed.data_mut().unwrap(),
        GemmInputA::Unpacked(a),
        GemmInputB::Packed(&packed_b),
        GemmOptions {
            a_quant: opts.a_quant,
            ..Default::default()
        },
    )
    .unwrap();
    expect_equal(&packed, &expected)
        .map_err(|err| format!("{} {} prepacked B: {}", gemm.kernel_name(), shape, err))?;

    Ok(())
}

/// Full-range `u8 x i8` inputs must give exact results on every kernel.
///
/// The x64 kernels without VNNI add pairs of `u8 x i8` products in 16 bits
/// (`vpmaddubsw`). Unless that sum is widened before it can saturate, results
/// are wrong for weights outside the 7-bit range, which is what quantizers
/// produce by default (eg. ONNX Runtime without `reduce_range`).
#[test]
fn test_gemm_u8i8_i32_full_range() -> Result<(), Box<dyn Error>> {
    for gemm in all_gemms::<u8, i8, i32>() {
        let mut lhs_rng = XorShiftRng::new(1234);
        let mut rhs_rng = XorShiftRng::new(5678);
        test_gemm_various_input_sizes(
            Some(&gemm),
            Some(&mut || lhs_rng.next()),
            Some(&mut || rhs_rng.next()),
        )
        .map_err(|err| format!("kernel {}: {}", gemm.kernel_name(), err))?;
    }
    Ok(())
}

/// Matrix and vector products whose `u8 x i8` product pairs overflow 16 bits.
///
/// Each pair of adjacent B rows `(2i, 2i + 1)` in a column holds one of the
/// pairs below, and A is close to 255, so `a0 * b0 + a1 * b1` is outside the
/// `i16` range for every pair but the mixed-sign ones, which are included as a
/// control.
#[test]
fn test_gemm_u8i8_i32_saturating_pairs() {
    #[derive(Clone, Copy, Debug)]
    struct Case {
        m: usize,
        n: usize,
        k: usize,
        zero_points: bool,
    }

    const PAIRS: [(i8, i8); 10] = [
        (127, 127),
        (-128, -128),
        (-127, -127),
        (100, 100),
        (-100, -100),
        (127, 2),
        (-128, -1),
        (64, 65),
        (127, -128),
        (-128, 127),
    ];

    let cases = [
        // Vector-matrix products. K covers multiples of the K tile (4) and
        // the SIMD width, and a remainder.
        Case {
            m: 1,
            n: 16,
            k: 8,
            zero_points: false,
        },
        Case {
            m: 1,
            n: 37,
            k: 70,
            zero_points: true,
        },
        // One full tile of the AVX2 (6x16) and AVX-512 (8x32) kernels.
        Case {
            m: 6,
            n: 16,
            k: 8,
            zero_points: false,
        },
        Case {
            m: 8,
            n: 32,
            k: 8,
            zero_points: false,
        },
        // Partial tiles and K not a multiple of 4.
        Case {
            m: 7,
            n: 33,
            k: 13,
            zero_points: true,
        },
        // Several tiles in each dimension, depth near the encoder's.
        Case {
            m: 64,
            n: 80,
            k: 256,
            zero_points: true,
        },
    ];

    cases.test_each(
        |&Case {
             m,
             n,
             k,
             zero_points,
         }| {
            let a = NdTensor::<u8, 2>::from_fn([m, k], |[r, c]| match (r + c) % 7 {
                0 => 254,
                1 => 250,
                _ => 255,
            });
            let b = NdTensor::<i8, 2>::from_fn([k, n], |[r, c]| {
                let (b0, b1) = PAIRS[(r / 2 + c) % PAIRS.len()];
                if r % 2 == 0 { b0 } else { b1 }
            });
            let a_zero: Vec<u8> = (0..m).map(|r| [128, 0, 255][r % 3]).collect();
            let b_zero: Vec<i8> = (0..n).map(|c| [0, -3, 5, -128][c % 4]).collect();

            for gemm in all_gemms::<u8, i8, i32>() {
                let (a_zero, b_zero) = if zero_points {
                    (Some(a_zero.as_slice()), Some(b_zero.as_slice()))
                } else {
                    (None, None)
                };
                if let Err(err) = compare_int8_matmul(&gemm, a.view(), b.view(), a_zero, b_zero) {
                    panic!("{}", err);
                }

                if m == 1 {
                    // Vector-matrix product with a transposed (column-major) B.
                    let mut b_t = NdTensor::<i8, 2>::zeros([n, k]);
                    for r in 0..k {
                        for c in 0..n {
                            b_t[[c, r]] = b[[r, c]];
                        }
                    }
                    let b_t = b_t.transposed();
                    assert_eq!(b_t.stride(0), 1);
                    if let Err(err) = compare_int8_matmul(&gemm, a.view(), b_t, a_zero, b_zero) {
                        panic!("transposed B: {}", err);
                    }
                }
            }
        },
    )
}

/// A GEMM whose B has panels that are safe for 16-bit pair sums and panels
/// that are not, in the same depth block and in different depth blocks.
///
/// x64 kernels without VNNI use a faster dot product for safe panels, so this
/// checks that each panel's flag is used for that panel only.
#[test]
fn test_gemm_u8i8_i32_mixed_safe_panels() {
    let (m, k, n) = (13, 1100, 80);
    let mut rng = XorShiftRng::new(1234);

    // 7-bit weights, which are safe...
    let mut b = NdTensor::<i8, 2>::from_simple_fn([k, n], || (rng.next_u64() % 128) as i8 - 64);
    // ...except for pairs in columns 16-31 in the first depth block (1024
    // rows for int8), and one pair in column 70 in the second.
    let unsafe_rows = [10, 512, 1022, 1030];
    for &row in &unsafe_rows[..3] {
        for col in 16..32 {
            b[[row, col]] = 127;
            b[[row + 1, col]] = 127;
        }
    }
    b[[1030, 70]] = -128;
    b[[1031, 70]] = -128;

    // Full-range activations, at 255 where the unsafe pairs are.
    let mut a = NdTensor::<u8, 2>::rand([m, k], &mut rng);
    for &row in &unsafe_rows {
        for r in 0..m {
            a[[r, row]] = 255;
            a[[r, row + 1]] = 255;
        }
    }

    let a_zero: Vec<u8> = (0..m).map(|r| (r * 20) as u8).collect();
    for gemm in all_gemms::<u8, i8, i32>() {
        for a_zero in [None, Some(a_zero.as_slice())] {
            if let Err(err) = compare_int8_matmul(&gemm, a.view(), b.view(), a_zero, None) {
                panic!("{}", err);
            }
        }
    }
}

#[test]
fn test_gemm_u8i8_i32_invalid_zero_point() {
    let mut rng = XorShiftRng::new(1234);
    let a = NdTensor::<u8, 2>::rand([5, 10], &mut rng);
    let b = NdTensor::<i8, 2>::rand([10, 3], &mut rng);

    fn gemm_opts<'a>(a_zero_point: &'a [u8], b_zero_point: &'a [i8]) -> GemmOpts<'a, u8, i8, i32> {
        GemmOpts {
            a_quant: Some(QuantParams {
                zero_point: a_zero_point,
            }),
            b_quant: Some(QuantParams {
                zero_point: b_zero_point,
            }),
            ..Default::default()
        }
    }
    let a_zero_point: Vec<_> = (0..a.rows()).map(|row| row as u8).collect();
    let b_zero_point: Vec<_> = (0..b.cols()).map(|col| col as i8).collect();

    // LHS zero point does not match LHS rows.
    let result = run_matmul(
        a.view(),
        b.view(),
        Some(gemm_opts(&[1, 2, 3], &b_zero_point)),
        None,
    );
    assert_eq!(result, Err(GemmError::WrongQuantParamSize));

    // RHS zero point does not match RHS columns.
    let result = run_matmul(
        a.view(),
        b.view(),
        Some(gemm_opts(&a_zero_point, &[1, 2, 3, 4])),
        None,
    );
    assert_eq!(result, Err(GemmError::WrongQuantParamSize));
}

#[test]
fn test_gemm_transposed() -> Result<(), Box<dyn Error>> {
    let mut rng = XorShiftRng::new(1234);
    let mut a = NdTensor::<f32, 2>::rand([20, 30], &mut rng);
    let mut b = NdTensor::rand([10, 20], &mut rng);

    // Transpose the input matrices. This will alter their row and column
    // strides and shapes, but not re-order the data.
    a.permute([1, 0]);
    b.permute([1, 0]);

    run_compare_matmul(a.view(), b.view(), None, None);

    Ok(())
}

#[test]
fn test_gemv_u8i8_i32_transposed() {
    #[derive(Debug)]
    struct Case {
        n: usize,
        k: usize,
    }

    let cases = [
        // K multiple of 4
        Case { k: 8, n: 5 },
        // K not a multiple of 4
        Case { k: 2, n: 5 },
    ];

    cases.test_each(|&Case { k, n }| {
        for gemm in all_gemms::<u8, i8, i32>() {
            let mut lhs_rng = XorShiftRng::new(1234);
            let mut rhs_rng = ReducedRangeRng::new(gemm.may_saturate(), 5678);

            let a = NdTensor::<u8, 2>::rand([1, k], &mut lhs_rng);
            let mut b = NdTensor::<i8, 2>::rand([n, k], &mut rhs_rng);

            // Transpose the input B matrix. This will alter the row and column
            // strides and shapes, but not re-order the data.
            b.permute([1, 0]);

            run_compare_matmul(a.view(), b.view(), None, Some(&gemm));
        }
    })
}

#[test]
fn test_gemm_alpha() -> Result<(), Box<dyn Error>> {
    let mut rng = XorShiftRng::new(1234);

    let a = NdTensor::rand([10, 5], &mut rng);
    let b = NdTensor::rand([5, 15], &mut rng);

    for gemm in all_gemms::<f32, f32, f32>() {
        for alpha in [0.0, 0.5, 1.0, 2.0] {
            let opts = Some(GemmOpts {
                alpha,
                ..Default::default()
            });
            run_compare_matmul(a.view(), b.view(), opts.clone(), Some(&gemm));
        }
    }

    Ok(())
}

#[test]
fn test_gemm_beta() {
    #[derive(Debug)]
    struct Case {
        m: usize,
        n: usize,
        k: usize,
    }

    let cases = [Case { m: 10, k: 5, n: 15 }, Case { m: 10, k: 0, n: 15 }];

    cases.test_each(|&Case { m, n, k }| {
        let mut rng = XorShiftRng::new(1234);
        let a = NdTensor::rand([m, k], &mut rng);
        let b = NdTensor::rand([k, n], &mut rng);

        for gemm in all_gemms::<f32, f32, f32>() {
            for beta in [0.5, 1.0, 2.0] {
                let mut result = NdTensor::rand([m, n], &mut rng);
                let mut expected = result.clone();
                let opts = Some(GemmOpts {
                    beta,
                    ..Default::default()
                });

                run_gemm(
                    result.view_mut(),
                    a.view(),
                    b.view(),
                    opts.clone(),
                    Some(&gemm),
                )
                .unwrap();
                reference_gemm(expected.view_mut(), a.view(), b.view(), opts);

                expect_equal(&result, &expected).unwrap();
            }
        }
    })
}

#[test]
fn test_gemm_beta_zero() {
    #[derive(Debug)]
    struct Case {
        m: usize,
        n: usize,
        k: usize,
    }

    let cases = [
        // Matrix-matrix multiplication
        Case {
            m: 20,
            n: 20,
            k: 20,
        },
        Case { m: 5, n: 5, k: 0 },
        // Vector-matrix multiplication
        Case { m: 1, n: 20, k: 20 },
    ];

    cases.test_each(|&Case { m, n, k }| {
        let mut rng = XorShiftRng::new(1234);
        let a = NdTensor::rand([m, k], &mut rng);
        let b = NdTensor::rand([k, n], &mut rng);

        // Create output buffer with NANs. This will cause incorrect
        // output if the GEMM impl incorrectly does `C = beta * C * alpha *
        // AB` instead of `C = alpha * AB` where beta is zero.
        let mut result = NdTensor::full([m, n], f32::NAN);

        // Test alpha values for which we may have special cases (0, 1) and
        // the general case.
        for alpha in [0., 0.5, 1.] {
            let opts = Some(GemmOpts {
                alpha,
                ..Default::default()
            });
            run_gemm(result.view_mut(), a.view(), b.view(), opts.clone(), None).unwrap();
            let expected = reference_matmul(a.view(), b.view(), opts);
            expect_equal(&result, &expected).unwrap();
        }
    })
}

#[test]
fn test_gemm_bias() {
    #[derive(Debug)]
    struct Case {
        m: usize,
        n: usize,
        k: usize,
    }

    let cases = [
        // Matrix-matrix
        Case { m: 10, n: 15, k: 5 },
        // Vector-matrix
        Case { m: 1, n: 15, k: 5 },
        // Vector-matrix, where n > minimum block size
        Case { m: 1, n: 129, k: 1 },
        // Case where k == 0
        Case { m: 5, n: 7, k: 0 },
    ];

    cases.test_each(|&Case { m, n, k }| {
        let mut rng = XorShiftRng::new(1234);

        let a = NdTensor::rand([m, k], &mut rng);
        let b = NdTensor::rand([k, n], &mut rng);

        // Column vector bias
        let bias: Vec<f32> = (0..a.rows()).map(|b| b as f32).collect();
        let opts = Some(GemmOpts {
            bias: Some(BiasVector::Column(&bias)),
            ..Default::default()
        });
        run_compare_matmul(a.view(), b.view(), opts, None);

        // Row vector bias
        let bias: Vec<f32> = (0..b.cols()).map(|b| b as f32).collect();
        let opts = Some(GemmOpts {
            bias: Some(BiasVector::Row(&bias)),
            ..Default::default()
        });
        run_compare_matmul(a.view(), b.view(), opts, None);
    })
}

#[test]
fn test_gemm_prepack() {
    #[derive(Clone, Debug)]
    struct Case {
        m: usize,
        n: usize,
        k: usize,
    }
    let cases = [
        // Small input that uses one block along each dimension.
        Case { m: 10, n: 15, k: 5 },
        // Empty row, column or depth dimension.
        Case { m: 0, n: 15, k: 5 },
        Case { m: 10, n: 0, k: 5 },
        Case { m: 10, n: 15, k: 0 },
        // Inputs with one dimension large enough to require multiple blocks.
        Case {
            m: ROW_BLOCK_SIZE * 2 + ROW_BLOCK_SIZE / 2,
            n: 15,
            k: 5,
        },
        Case {
            m: 10,
            n: COL_BLOCK_SIZE * 2 + COL_BLOCK_SIZE / 2,
            k: 5,
        },
        Case {
            m: 10,
            n: 15,
            k: DEPTH_BLOCK_SIZE * 2 + DEPTH_BLOCK_SIZE / 2,
        },
    ];

    cases.test_each_clone(|case| {
        let Case { m, n, k } = case;

        let mut rng = XorShiftRng::new(1234);
        let a = NdTensor::rand([m, k], &mut rng);
        let b = NdTensor::rand([k, n], &mut rng);

        let gemm = GemmExecutor::new();

        let packed_a = gemm.prepack_a(a.view());
        let packed_b = gemm.prepack_b(b.view());

        let mut result = NdTensor::zeros([m, n]);

        gemm.gemm(
            result.data_mut().unwrap(),
            GemmInputA::Packed(&packed_a),
            GemmInputB::Packed(&packed_b),
            GemmOptions {
                beta: 1.,
                ..Default::default()
            },
        )
        .unwrap();

        // Compare the results of pre-packed GEMM to unpacked GEMM rather
        // than reference GEMM because a) it is faster for large inputs
        // and b) in the case where K is large, the accumulated numerical
        // differences will be smaller.
        let mut expected = NdTensor::zeros(result.shape());
        gemm.gemm(
            expected.data_mut().unwrap(),
            GemmInputA::Unpacked(a.view()),
            GemmInputB::Unpacked(b.view()),
            GemmOptions {
                beta: 1.,
                ..Default::default()
            },
        )
        .unwrap();

        expect_equal(&result, &expected).unwrap();
    })
}

#[test]
fn test_gemm_prepack_int8_quant() {
    #[derive(Clone, Debug)]
    struct Case {
        k: usize,
    }

    let cases = [
        Case { k: 30 },
        // Empty depth dimension.
        Case { k: 0 },
    ];

    cases.test_each_clone(|Case { k }| {
        let (m, n) = (10, 20);
        let mut rng = XorShiftRng::new(1234);
        let a = NdTensor::<u8, 2>::rand([m, k], &mut rng);
        let b = NdTensor::<i8, 2>::rand([k, n], &mut rng);
        let a_zero: Vec<u8> = (0..m as u8).collect();
        let b_zero: Vec<i8> = (0..n as i8).collect();
        let a_quant = QuantParams {
            zero_point: &a_zero,
        };
        let b_quant = QuantParams {
            zero_point: &b_zero,
        };

        let gemm = GemmExecutor::<u8, i8, i32>::default();
        let packed_a = gemm.prepack_a_quantized(a.view(), a_quant).unwrap();
        let packed_b = gemm.prepack_b_quantized(b.view(), b_quant).unwrap();

        let run_gemm = |a: GemmInputA<u8>,
                        b: GemmInputB<i8>,
                        a_quant: Option<QuantParams<u8>>,
                        b_quant: Option<QuantParams<i8>>| {
            let mut result = NdTensor::zeros([m, n]);
            gemm.gemm(
                result.data_mut().unwrap(),
                a,
                b,
                GemmOptions {
                    a_quant,
                    b_quant,
                    ..Default::default()
                },
            )
            .unwrap();
            result
        };

        let expected = run_gemm(
            GemmInputA::Unpacked(a.view()),
            GemmInputB::Unpacked(b.view()),
            Some(a_quant),
            Some(b_quant),
        );
        let packed_a_result = run_gemm(
            GemmInputA::Packed(&packed_a),
            GemmInputB::Unpacked(b.view()),
            None,
            Some(b_quant),
        );
        let packed_b_result = run_gemm(
            GemmInputA::Unpacked(a.view()),
            GemmInputB::Packed(&packed_b),
            Some(a_quant),
            None,
        );

        assert_eq!(packed_a_result, expected);
        assert_eq!(packed_b_result, expected);
    })
}

#[test]
fn test_gemm_packed_input_with_quant_params() {
    let (m, n, k) = (4, 5, 6);
    let a = NdTensor::<u8, 2>::zeros([m, k]);
    let b = NdTensor::<i8, 2>::zeros([k, n]);
    let a_zero = vec![1u8; m];
    let b_zero = vec![2i8; n];
    let a_quant = QuantParams {
        zero_point: &a_zero,
    };
    let b_quant = QuantParams {
        zero_point: &b_zero,
    };

    let gemm = GemmExecutor::<u8, i8, i32>::default();
    let packed_a = gemm.prepack_a_quantized(a.view(), a_quant).unwrap();
    let packed_b = gemm.prepack_b_quantized(b.view(), b_quant).unwrap();
    let mut result = NdTensor::zeros([m, n]);

    let packed_a_err = gemm.gemm(
        result.data_mut().unwrap(),
        GemmInputA::Packed(&packed_a),
        GemmInputB::Unpacked(b.view()),
        GemmOptions {
            a_quant: Some(a_quant),
            b_quant: Some(b_quant),
            ..Default::default()
        },
    );
    assert_eq!(packed_a_err, Err(GemmError::QuantParamsWithPackedInput));

    let packed_b_err = gemm.gemm(
        result.data_mut().unwrap(),
        GemmInputA::Unpacked(a.view()),
        GemmInputB::Packed(&packed_b),
        GemmOptions {
            a_quant: Some(a_quant),
            b_quant: Some(b_quant),
            ..Default::default()
        },
    );
    assert_eq!(packed_b_err, Err(GemmError::QuantParamsWithPackedInput));
}

#[test]
fn test_gemm_prepack_wrong_quant_param_size() {
    let (m, n, k) = (4, 5, 6);
    let a = NdTensor::<u8, 2>::zeros([m, k]);
    let b = NdTensor::<i8, 2>::zeros([k, n]);
    let a_zero = vec![1u8; m - 1];
    let b_zero = vec![2i8; n - 1];

    let gemm = GemmExecutor::<u8, i8, i32>::default();

    let packed_a = gemm.prepack_a_quantized(
        a.view(),
        QuantParams {
            zero_point: &a_zero,
        },
    );
    assert_eq!(packed_a.err(), Some(GemmError::WrongQuantParamSize));

    let packed_b = gemm.prepack_b_quantized(
        b.view(),
        QuantParams {
            zero_point: &b_zero,
        },
    );
    assert_eq!(packed_b.err(), Some(GemmError::WrongQuantParamSize));
}

// Simplified version of the im2col builder used by convolution code.
//
// This builds a mapping between elements of an image and a
// `[chans, height x width]` matrix where `image[c, y, x]` maps to
// `im2col_matrix[c, y / width, y % width]`.
fn build_im2col<T: Copy>(
    image: NdTensorView<T, 3>,
    col_count_step: usize,
    row_count_step: usize,
) -> Im2Col<T> {
    let [chans, img_h, img_w] = image.shape();
    let [chan_stride, h_stride, w_stride] = image.strides();

    let n_cols = img_w * img_h;
    let n_cols_padded = n_cols.next_multiple_of(col_count_step);

    let rows = chans;
    let n_rows_padded = rows.next_multiple_of(row_count_step);

    let mut row_offsets = RowOffsets {
        chan: (0..rows as i32)
            .map(|chan| chan * chan_stride as i32)
            .collect(),
        y: vec![0; rows],
        x: vec![0; rows],
    };

    for _ in rows..n_rows_padded {
        row_offsets.chan.push(i32::MAX);
        row_offsets.x.push(i32::MAX);
        row_offsets.y.push(i32::MAX);
    }

    let mut col_offsets = ColOffsets {
        y: (0..n_cols)
            .map(|i| i as i32 / img_w as i32)
            .map(|y| y * h_stride as i32)
            .collect(),
        x: (0..n_cols)
            .map(|i| i as i32 % img_w as i32)
            .map(|x| x * w_stride as i32)
            .collect(),
    };
    for _ in n_cols..n_cols_padded {
        col_offsets.y.push(i32::MAX);
        col_offsets.x.push(i32::MAX);
    }

    let max_y_offset = (img_h - 1) * h_stride;
    let max_x_offset = (img_w - 1) * w_stride;

    Im2Col {
        image,
        row_offsets,
        col_offsets,
        n_cols,
        n_rows: rows,
        max_y_offset: max_y_offset as i32,
        max_x_offset: max_x_offset as i32,
    }
}

#[test]
fn test_gemm_im2col_f32() -> Result<(), Box<dyn Error>> {
    let mut rng = XorShiftRng::new(1234);
    let gemm = GemmExecutor::default();

    // nb. If the test fails, debug by setting dimensions to 1.
    let img_h = 2;
    let img_w = 2;
    let img_chans = 2;
    let kernel_chans = 3;

    let img = NdTensor::<f32, 3>::rand([img_chans, img_h, img_w], &mut rng);
    let im2col = build_im2col(
        img.view(),
        gemm.im2col_col_count_step(),
        gemm.im2col_row_count_step(),
    );

    let kernel_mat = NdTensor::<f32, 2>::rand([kernel_chans, img_chans], &mut rng);
    let mut output_mat = NdTensor::<f32, 2>::zeros([kernel_chans, img_h * img_w]);

    gemm.gemm(
        output_mat.data_mut().unwrap(),
        GemmInputA::Unpacked(kernel_mat.view()),
        GemmInputB::Im2Col(&im2col),
        GemmOptions::default(),
    )
    .unwrap();

    let mut expected = NdTensor::<f32, 2>::zeros([kernel_chans, im2col.cols()]);
    for i in 0..expected.rows() {
        for j in 0..expected.cols() {
            let mut acc = 0.;
            for k in 0..kernel_mat.cols() {
                acc += kernel_mat[[i, k]] * img[[k, j / img_w, j % img_w]];
            }
            expected[[i, j]] = acc;
        }
    }
    expect_equal(&output_mat, &expected)?;

    Ok(())
}

#[test]
fn test_gemm_im2col_u8i8_i32() -> Result<(), Box<dyn Error>> {
    let mut rng = XorShiftRng::new(1234);

    // nb. If the test fails, debug by setting dimensions to 1.
    let img_h = 2;
    let img_w = 2;
    let img_chans = 2;
    let kernel_chans = 3;

    let img = NdTensor::<i8, 3>::rand([img_chans, img_h, img_w], &mut rng);

    for gemm in all_gemms() {
        let im2col = build_im2col(
            img.view(),
            gemm.im2col_col_count_step(),
            gemm.im2col_row_count_step(),
        );
        let kernel_mat = NdTensor::<u8, 2>::rand([kernel_chans, img_chans], &mut rng);
        let mut output_mat = NdTensor::<i32, 2>::zeros([kernel_chans, img_h * img_w]);

        gemm.gemm(
            output_mat.data_mut().unwrap(),
            GemmInputA::Unpacked(kernel_mat.view()),
            GemmInputB::Im2Col(&im2col),
            GemmOptions::default(),
        )
        .unwrap();

        let mut expected = NdTensor::<i32, 2>::zeros([kernel_chans, im2col.cols()]);
        for i in 0..expected.rows() {
            for j in 0..expected.cols() {
                let mut acc = 0;
                for k in 0..kernel_mat.cols() {
                    acc += kernel_mat[[i, k]] as i32 * img[[k, j / img_w, j % img_w]] as i32;
                }
                expected[[i, j]] = acc;
            }
        }
        expect_equal(&output_mat, &expected)?;
    }

    Ok(())
}

fn reference_gemm_f32_with_block_quantized_rhs(
    lhs: NdTensorView<f32, 2>,
    rhs: NdTensorView<u8, 3>,
    rhs_scales: NdTensorView<f32, 2>,
) -> NdTensor<f32, 2> {
    let [m, k] = lhs.shape();
    let [n, _k_blocks, block_size] = rhs.shape();
    let elems_per_block = block_size * 2;
    let zero_point = 8;

    let mut out = NdTensor::zeros([m, n]);

    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.;
            for ki in 0..k {
                let k_block = ki / elems_per_block;
                let block_idx = ki % elems_per_block;
                let scale = rhs_scales[[col, k_block]];

                let byte = rhs[[col, k_block, block_idx / 2]];
                let elem = if ki % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                let dequantized_elem = (elem as i32 - zero_point) as f32 * scale;

                acc += lhs[[row, ki]] * dequantized_elem;
            }
            out[[row, col]] = acc;
        }
    }

    out
}

#[test]
fn test_gemm_f32_with_block_quantized_rhs() {
    #[derive(Clone, Debug)]
    struct Case {
        m: usize,
        n: usize,
        k: usize,
        // Number of elements in each quantized K block. Must be >= 16.
        block_size: usize,
    }

    let cases = [
        // Vector-matrix product
        Case {
            m: 1,
            n: 17,
            k: 32,
            block_size: 16,
        },
        Case {
            m: 1,
            n: 17,
            k: 32,
            block_size: 32,
        },
        // Matrix-matrix product
        Case {
            m: 4,
            n: 17,
            k: 32,
            block_size: 16,
        },
        Case {
            m: 4,
            n: 16,
            k: 32,
            block_size: 32,
        },
        Case {
            m: 4,
            n: 16,
            k: 64,
            block_size: 64,
        },
        // Smallest supported input
        Case {
            m: 1,
            n: 1,
            k: 16,
            block_size: 16,
        },
    ];

    cases.test_each_clone(|case| {
        let Case {
            m,
            n,
            k,
            block_size,
        } = case;

        let n_bits = 4u8;
        let elements_per_byte = 8 / n_bits.as_usize();
        let block_bytes = block_size / elements_per_byte;

        let mut rng = XorShiftRng::new(1234);
        let lhs = NdTensor::<f32, 2>::rand([m, k], &mut rng);
        let rhs = NdTensor::<u8, 3>::rand([n, k / block_size, block_bytes], &mut rng);
        let rhs = rhs.to_contiguous();
        let rhs_scales = NdTensor::<f32, 2>::rand([n, k / block_size], &mut rng);
        let rhs_scales = rhs_scales.to_contiguous();
        let rhs_bqm = BlockQuantizedMatrix::new(rhs.view(), rhs_scales.view(), n_bits).unwrap();
        assert_eq!(rhs_bqm.elements_per_block(), block_size);
        assert_eq!(lhs.cols(), rhs_bqm.rows());

        let expected = reference_gemm_f32_with_block_quantized_rhs(
            lhs.view(),
            rhs.view().into(),
            rhs_scales.view().into(),
        );

        for gemm in all_gemms() {
            let mut output = NdTensor::<f32, 2>::zeros([m, n]);
            gemm.gemm(
                output.view_mut().data_mut().unwrap(),
                GemmInputA::Unpacked(lhs.view()),
                GemmInputB::BlockQuantized(rhs_bqm),
                GemmOptions::default(),
            )
            .unwrap();

            expect_equal(&output, &expected).unwrap();
        }
    });
}

#[test]
fn test_gemv() {
    #[derive(Clone, Copy, Debug)]
    enum Strides {
        Contiguous,
        Transposed,
        Other,
    }

    #[derive(Debug)]
    struct Case {
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
        bias: Option<f32>,
        b_strides: Strides,
    }

    impl Default for Case {
        fn default() -> Case {
            Case {
                n: 16,
                k: 16,
                alpha: 1.,
                beta: 0.,
                bias: None,
                b_strides: Strides::Contiguous,
            }
        }
    }

    let cases = [
        // Empty inputs
        Case {
            n: 0,
            k: 1,
            ..Default::default()
        },
        Case {
            n: 1,
            k: 0,
            ..Default::default()
        },
        // Smallest possible input
        Case {
            n: 1,
            k: 1,
            ..Default::default()
        },
        // n is a multiple of the tile size (16 for AVX 2 / FMA)
        Case {
            n: 16,
            k: 16,
            ..Default::default()
        },
        // n is not an exact multiple of the tile size
        Case {
            n: 20,
            k: 16,
            ..Default::default()
        },
        // n exceeds column block size
        Case {
            n: 300,
            k: 16,
            ..Default::default()
        },
        // k exceeds depth block size
        Case {
            n: 20,
            k: 300,
            ..Default::default()
        },
        // beta value = 0.
        Case {
            n: 20,
            k: 300,
            beta: 0.,
            ..Default::default()
        },
        // Non-standard beta value
        Case {
            n: 20,
            k: 300,
            beta: 0.5,
            ..Default::default()
        },
        // Non-standard alpha value
        Case {
            n: 20,
            k: 20,
            alpha: 0.5,
            ..Default::default()
        },
        // Test with bias
        Case {
            n: 20,
            k: 20,
            bias: Some(0.5),
            ..Default::default()
        },
        // Transposed matrix. Note both `n` and `k` are chosen to not be
        // an exact multiple of column or depth tile sizes.
        Case {
            n: 21,
            k: 21,
            b_strides: Strides::Transposed,
            ..Default::default()
        },
        // Transposed matrix with beta != 0
        Case {
            n: 21,
            k: 21,
            beta: 1.,
            b_strides: Strides::Transposed,
            ..Default::default()
        },
        // Transposed matrix with alpha != 1
        Case {
            n: 20,
            k: 20,
            alpha: 0.5,
            b_strides: Strides::Transposed,
            ..Default::default()
        },
        // Matrix with non-unit strides
        Case {
            n: 21,
            k: 21,
            b_strides: Strides::Other,
            ..Default::default()
        },
        // Matrix with non-unit strides, beta != 0
        Case {
            n: 21,
            k: 21,
            beta: 0.5,
            b_strides: Strides::Other,
            ..Default::default()
        },
        // Matrix with non-unit strides, alpha != 1
        Case {
            n: 21,
            k: 21,
            alpha: 0.5,
            b_strides: Strides::Other,
            ..Default::default()
        },
    ];

    cases.test_each(|case| {
        let &Case {
            n,
            k,
            alpha,
            beta,
            bias,
            b_strides,
        } = case;

        let mut rng = XorShiftRng::new(1234);
        let a = NdTensor::rand([1, k], &mut rng);
        let mut b = NdTensor::rand([k, n], &mut rng);
        match b_strides {
            Strides::Contiguous => {}
            Strides::Transposed => {
                b.transpose();
            }
            Strides::Other => {
                b = NdTensor::from_data_with_strides([k, n / 2], b.to_vec(), [b.stride(0), 2])
                    .unwrap();
            }
        }

        let mut result = NdTensor::zeros([1, b.size(1)]);
        let bias_array = bias.map(|b| [b]);
        let opts = Some(GemmOpts {
            alpha,
            beta,
            bias: bias_array
                .as_ref()
                .map(|b| BiasVector::Column(b.as_slice())),
            ..Default::default()
        });

        run_gemm(result.view_mut(), a.view(), b.view(), opts.clone(), None).unwrap();

        let mut expected = NdTensor::zeros([1, b.size(1)]);
        reference_gemm(expected.view_mut(), a.view(), b.view(), opts);

        expect_equal(&result, &expected).unwrap();
    })
}

struct BenchCase {
    m: usize,
    n: usize,
    k: usize,
    transpose_b: bool,
}

enum Format {
    Pretty,
    Csv,
}

fn run_gemm_bench<LhsT, RhsT, OutT>(cases: &[BenchCase], format: Format)
where
    GemmExecutor<LhsT, RhsT, OutT>: Default,
    LhsT: GemmInT,
    RhsT: GemmInT,
    OutT: GemmOutT + Default,
    XorShiftRng: RandomSource<LhsT>,
    XorShiftRng: RandomSource<RhsT>,
{
    let gemm = GemmExecutor::<LhsT, RhsT, OutT>::default();
    println!("Testing kernel {}", gemm.kernel_name());

    // Print header
    match format {
        Format::Csv => {
            println!("m,n,k,duration_ms,gflops");
        }
        Format::Pretty => {}
    }

    for &BenchCase {
        m,
        n,
        k,
        transpose_b,
    } in cases
    {
        // Adjust number of iterations based on a target amount of work,
        // so that each case takes roughly the same amount of time, assuming
        // equal efficiency.
        let target_iters = 512;
        let target_ops: u64 = 512 * 512 * 512 * target_iters;
        let iters = target_ops / (m * n * k) as u64;

        // Cap the number of iterations, for cases where the equal-efficiency
        // assumption is untrue.
        let iters = iters.min(target_iters);

        let mut rng = XorShiftRng::new(1234);
        let mut result = NdTensor::<OutT, 2>::zeros([m, n]);
        let a = NdTensor::<LhsT, 2>::rand([m, k], &mut rng);
        let b = if transpose_b {
            let mut b = NdTensor::<RhsT, 2>::rand([n, k], &mut rng);
            b.transpose();
            b
        } else {
            NdTensor::<RhsT, 2>::rand([k, n], &mut rng)
        };

        let start = Instant::now();
        for _i in 0..iters {
            run_gemm(result.view_mut(), a.view(), b.view(), None, Some(&gemm)).unwrap();
        }
        let duration = start.elapsed();

        // Calculate throughput. For comparison, the theoretical maximum
        // GFLOPS for a single core (`RAYON_NUM_THREADS=1`) can be computed
        // as:
        //
        //     frequency * simd_width * fma_throughput * fma_units
        //
        // Where:
        //  - `frequency` is the max frequency in Ghz
        //  - `simd_width` is the # of f32 values in a vector register
        //  - `fma_throughput` is the number of ops/cycle
        //  - `fma_units` is the number of execution units
        //
        // On an Intel Skylake CPU for example, `simd_width` will be
        // 8 (256-bit AVX 2 / 32-bit float), `fma_throughput` is 2,
        //   `fma_units` is 2. For a 3.4Ghz CPU this would give a max
        //   theoretical peak of 3.4 * 8 * 2 * 2 = 108.8 GFLOPS.

        let flops = (2 * m as u64 * n as u64 * k as u64 * iters) as f32 / duration.as_secs_f32();
        let gflops = flops / (10f32).powi(9);
        let duration_ms = duration.as_secs_f64() * 1000.0;

        match format {
            Format::Pretty => {
                println!(
                    "m {} n {} k {} iters {}. Duration {:.3}ms ({:.3}ms/iter). GFLOPS {:.1}",
                    m,
                    n,
                    k,
                    iters,
                    duration_ms,
                    duration_ms / iters as f64,
                    gflops,
                );
            }
            Format::Csv => {
                println!("{},{},{},{:.3},{:.1}", m, n, k, duration_ms, gflops);
            }
        }
    }
}

// Run with `cargo test --release bench_gemm_mix -- --nocapture --ignored`
#[test]
#[ignore]
fn bench_gemm_mix() {
    type Case = BenchCase;

    let cases = [
        // Square output matrix
        Case {
            m: 512,
            n: 512,
            k: 512,
            transpose_b: false,
        },
        // Larger square output matrix
        Case {
            m: 1024,
            n: 1024,
            k: 1024,
            transpose_b: false,
        },
        // Wide output matrix
        Case {
            m: 128,
            n: 2048,
            k: 512,
            transpose_b: false,
        },
        // Tall output matrix
        Case {
            m: 2048,
            n: 128,
            k: 512,
            transpose_b: false,
        },
        // Vector-matrix. This is common in transformer decoders for example.
        Case {
            m: 1,
            n: 4096,
            k: 512,
            transpose_b: false,
        },
        Case {
            m: 1,
            n: 4096,
            k: 512,
            transpose_b: true,
        },
    ];

    println!("f32 x f32 -> f32");
    run_gemm_bench::<f32, f32, f32>(&cases, Format::Pretty);

    println!("u8 x i8 -> i32");
    run_gemm_bench::<u8, i8, i32>(&cases, Format::Pretty);
}

/// Benchmark the GEMMs listed in a CSV file, eg. the matrix multiplications of
/// one model run, to compare kernels or builds.
///
/// Environment variables:
///
/// - `RTEN_BENCH_SHAPES`: file with lines `m,k,n,count`. Lines starting with
///   `#` or `m` are skipped.
/// - `RTEN_BENCH_KERNEL`: kernel name (eg. `x86_64-f32-fma`,
///   `x86_64-u8i8i32-avx2`, `generic-u8i8i32`).
/// - `RTEN_BENCH_REPS` (default 5) and `RTEN_BENCH_WARMUP` (default 2).
/// - `RTEN_BENCH_WEIGHT_BITS`: 8 (default) for full-range int8 weights, 7
///   for weights in `[-64, 63]`.
///
/// B is prepacked, as model weights are. Int8 inputs use the full `u8` and
/// `i8` ranges and a per-row LHS zero point of 128. Each repetition runs every
/// shape `count` times and prints the total time; the median time per shape
/// is printed at the end.
///
/// Run with `cargo test --release -p rten-gemm bench_gemm_shapes -- --ignored
/// --nocapture`. Set `RAYON_NUM_THREADS=1` for single-threaded timings.
#[test]
#[ignore]
fn bench_gemm_shapes() {
    let shapes_path = std::env::var("RTEN_BENCH_SHAPES").expect("RTEN_BENCH_SHAPES not set");
    let kernel = std::env::var("RTEN_BENCH_KERNEL").expect("RTEN_BENCH_KERNEL not set");
    let env_usize = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .map(|v| v.parse::<usize>().unwrap())
            .unwrap_or(default)
    };
    let reps = env_usize("RTEN_BENCH_REPS", 5);
    let warmup = env_usize("RTEN_BENCH_WARMUP", 2);
    // Int8 weights are full-range (8) or drawn from [-64, 63] (7).
    let weight_bits = env_usize("RTEN_BENCH_WEIGHT_BITS", 8);
    assert!(weight_bits == 7 || weight_bits == 8);

    let shapes: Vec<[usize; 4]> = std::fs::read_to_string(&shapes_path)
        .unwrap()
        .lines()
        .map(|line| line.trim())
        .filter(|line| !line.is_empty() && !line.starts_with('#') && !line.starts_with('m'))
        .map(|line| {
            let fields: Vec<usize> = line.split(',').map(|f| f.trim().parse().unwrap()).collect();
            fields.try_into().expect("expected `m,k,n,count`")
        })
        .collect();

    /// Prepared inputs for one shape, and a closure-free way to run it.
    trait ShapeRun {
        fn run(&mut self);
    }

    struct Int8Run {
        gemm: std::rc::Rc<GemmExecutor<u8, i8, i32>>,
        a: NdTensor<u8, 2>,
        a_zero: Vec<u8>,
        b: super::PackedBMatrix<i8>,
        out: Vec<i32>,
    }

    impl ShapeRun for Int8Run {
        fn run(&mut self) {
            self.gemm
                .gemm(
                    &mut self.out,
                    GemmInputA::Unpacked(self.a.view()),
                    GemmInputB::Packed(&self.b),
                    GemmOptions {
                        a_quant: Some(QuantParams {
                            zero_point: &self.a_zero,
                        }),
                        ..Default::default()
                    },
                )
                .unwrap();
        }
    }

    struct F32Run {
        gemm: std::rc::Rc<GemmExecutor<f32, f32, f32>>,
        a: NdTensor<f32, 2>,
        b: super::PackedBMatrix<f32>,
        out: Vec<f32>,
    }

    impl ShapeRun for F32Run {
        fn run(&mut self) {
            self.gemm
                .gemm(
                    &mut self.out,
                    GemmInputA::Unpacked(self.a.view()),
                    GemmInputB::Packed(&self.b),
                    GemmOptions::default(),
                )
                .unwrap();
        }
    }

    let mut rng = XorShiftRng::new(1234);
    let mut runs: Vec<Box<dyn ShapeRun>> = Vec::new();

    let int8_gemm = all_gemms::<u8, i8, i32>()
        .find(|g| g.kernel_name() == kernel)
        .map(std::rc::Rc::new);
    let f32_gemm = all_gemms::<f32, f32, f32>()
        .find(|g| g.kernel_name() == kernel)
        .map(std::rc::Rc::new);

    for &[m, k, n, _count] in &shapes {
        if let Some(gemm) = &int8_gemm {
            let a = NdTensor::<u8, 2>::rand([m, k], &mut rng);
            let b = if weight_bits == 7 {
                NdTensor::<i8, 2>::from_simple_fn([k, n], || (rng.next_u64() % 128) as i8 - 64)
            } else {
                NdTensor::<i8, 2>::rand([k, n], &mut rng)
            };
            let b_zero = vec![0i8; n];
            let b = gemm
                .prepack_b_quantized(
                    b.view(),
                    QuantParams {
                        zero_point: &b_zero,
                    },
                )
                .unwrap();
            runs.push(Box::new(Int8Run {
                gemm: gemm.clone(),
                a,
                a_zero: vec![128; m],
                b,
                out: vec![0; m * n],
            }));
        } else if let Some(gemm) = &f32_gemm {
            let a = NdTensor::<f32, 2>::rand([m, k], &mut rng);
            let b = NdTensor::<f32, 2>::rand([k, n], &mut rng);
            let b = gemm.prepack_b(b.view());
            runs.push(Box::new(F32Run {
                gemm: gemm.clone(),
                a,
                b,
                out: vec![0.; m * n],
            }));
        } else {
            panic!("kernel {} is not available", kernel);
        }
    }

    println!(
        "bench_gemm_shapes kernel {} shapes {} gemms {} reps {} warmup {} threads {}",
        kernel,
        shapes.len(),
        shapes.iter().map(|s| s[3]).sum::<usize>(),
        reps,
        warmup,
        rayon::current_num_threads()
    );

    let mut shape_times: Vec<Vec<f64>> = vec![Vec::new(); shapes.len()];
    for rep in 0..warmup + reps {
        let mut total = 0.;
        for (i, (run, shape)) in runs.iter_mut().zip(&shapes).enumerate() {
            let start = Instant::now();
            for _ in 0..shape[3] {
                run.run();
            }
            let ms = start.elapsed().as_secs_f64() * 1000.;
            total += ms;
            if rep >= warmup {
                shape_times[i].push(ms);
            }
        }
        if rep >= warmup {
            println!("rep {} total_ms {:.4}", rep - warmup, total);
        }
    }

    for (shape, times) in shapes.iter().zip(&mut shape_times) {
        times.sort_by(|a, b| a.total_cmp(b));
        let median = times[times.len() / 2];
        println!(
            "shape m {} k {} n {} count {} median_ms {:.4}",
            shape[0], shape[1], shape[2], shape[3], median
        );
    }
}

/// Benchmark products of an f32 LHS and a 4-bit block-quantized RHS, as in
/// `MatMulNBits`, for the shapes listed in a CSV file.
///
/// Environment variables as for [`bench_gemm_shapes`], except:
///
/// - `RTEN_BENCH_KERNEL`: `nbits-f32` for the f32 GEMM with a dequantizing
///   packer (`MatMulNBits` with `accuracy_level = 0`, and before E3 also for
///   matrices with `accuracy_level = 4`), or `nbits-int8` for int8 compute
///   via `BlockQuantizedGemm` (including the per-call quantization of the LHS).
/// - `RTEN_BENCH_BLOCK_SIZE` (default 32): elements per quantization block.
/// - `RTEN_BENCH_SEED` (default 1234): seed of the random inputs.
#[test]
#[ignore]
fn bench_nbits_shapes() {
    use crate::{BlockQuantizedGemm, BlockQuantizedMatrix, ComputeMode, GemmUninitOptions};
    use rten_tensor::Contiguous;

    let shapes_path = std::env::var("RTEN_BENCH_SHAPES").expect("RTEN_BENCH_SHAPES not set");
    let kernel = std::env::var("RTEN_BENCH_KERNEL").expect("RTEN_BENCH_KERNEL not set");
    let env_usize = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .map(|v| v.parse::<usize>().unwrap())
            .unwrap_or(default)
    };
    let reps = env_usize("RTEN_BENCH_REPS", 5);
    let warmup = env_usize("RTEN_BENCH_WARMUP", 2);
    let block_size = env_usize("RTEN_BENCH_BLOCK_SIZE", 32);
    let int8 = match kernel.as_str() {
        "nbits-int8" => true,
        "nbits-f32" => false,
        _ => panic!("RTEN_BENCH_KERNEL must be nbits-int8 or nbits-f32"),
    };

    let shapes: Vec<[usize; 4]> = std::fs::read_to_string(&shapes_path)
        .unwrap()
        .lines()
        .map(|line| line.trim())
        .filter(|line| !line.is_empty() && !line.starts_with('#') && !line.starts_with('m'))
        .map(|line| {
            let fields: Vec<usize> = line.split(',').map(|f| f.trim().parse().unwrap()).collect();
            fields.try_into().expect("expected `m,k,n,count`")
        })
        .collect();

    struct Inputs {
        lhs: NdTensor<f32, 2>,
        rhs_data: NdTensor<u8, 3>,
        rhs_scales: NdTensor<f32, 2>,
        out: Vec<f32>,
    }

    let mut rng = XorShiftRng::new(env_usize("RTEN_BENCH_SEED", 1234) as u64);
    let mut inputs: Vec<Inputs> = shapes
        .iter()
        .map(|&[m, k, n, _count]| {
            assert!(k.is_multiple_of(block_size));
            Inputs {
                lhs: NdTensor::rand([m, k], &mut rng),
                rhs_data: NdTensor::rand([n, k / block_size, block_size / 2], &mut rng),
                rhs_scales: NdTensor::rand([n, k / block_size], &mut rng),
                out: Vec::with_capacity(m * n),
            }
        })
        .collect();

    let f32_gemm = GemmExecutor::<f32>::default();
    let int8_gemm = BlockQuantizedGemm::new().with_compute(ComputeMode::Int8);
    assert!(!int8 || BlockQuantizedGemm::is_compute_optimized(ComputeMode::Int8));

    println!(
        "bench_nbits_shapes kernel {} f32 kernel {} block {} seed {} shapes {} reps {} warmup {} threads {}",
        kernel,
        f32_gemm.kernel_name(),
        block_size,
        env_usize("RTEN_BENCH_SEED", 1234),
        shapes.len(),
        reps,
        warmup,
        rayon::current_num_threads()
    );

    let mut shape_times: Vec<Vec<f64>> = vec![Vec::new(); shapes.len()];
    for rep in 0..warmup + reps {
        let mut total = 0.;
        for (i, (input, shape)) in inputs.iter_mut().zip(&shapes).enumerate() {
            let [m, k, _n, count] = *shape;
            let start = Instant::now();
            for _ in 0..count {
                let bqm = BlockQuantizedMatrix::new(
                    Contiguous::new(input.rhs_data.view()).unwrap(),
                    Contiguous::new(input.rhs_scales.view()).unwrap(),
                    4,
                )
                .unwrap();
                if int8 {
                    int8_gemm
                        .batched_gemm_uninit(
                            input.out.spare_capacity_mut(),
                            input.lhs.reshaped([1, m, k]).view(),
                            bqm,
                        )
                        .unwrap();
                } else {
                    f32_gemm
                        .gemm_uninit(
                            input.out.spare_capacity_mut(),
                            GemmInputA::Unpacked(input.lhs.view()),
                            GemmInputB::BlockQuantized(bqm),
                            GemmUninitOptions::default(),
                        )
                        .unwrap();
                }
            }
            let ms = start.elapsed().as_secs_f64() * 1000.;
            total += ms;
            if rep >= warmup {
                shape_times[i].push(ms);
            }
        }
        if rep >= warmup {
            println!("rep {} total_ms {:.4}", rep - warmup, total);
        }
    }

    for (shape, times) in shapes.iter().zip(&mut shape_times) {
        times.sort_by(|a, b| a.total_cmp(b));
        let median = times[times.len() / 2];
        println!(
            "shape m {} k {} n {} count {} median_ms {:.4}",
            shape[0], shape[1], shape[2], shape[3], median
        );
    }
}

#[test]
#[ignore]
fn bench_gemm_size_range() {
    let cases: Vec<_> = (1..512)
        .map(|size| BenchCase {
            m: size,
            n: size,
            k: size,
            transpose_b: false,
        })
        .collect();
    run_gemm_bench::<f32, f32, f32>(&cases, Format::Csv);
}

#[test]
#[ignore]
fn bench_prepack_a() {
    let gemm = GemmExecutor::<f32>::new();
    let mut rng = XorShiftRng::new(1234);
    let m = 1024;
    let n = 1024;
    let iters = 1000;
    let a = NdTensor::rand([m, n], &mut rng);

    run_bench(
        10,
        Some(&format!("m {} n {} iters {}", m, n, iters)),
        || {
            for _i in 0..iters {
                gemm.prepack_a(a.view());
            }
        },
    );
}

/// Print whether RTen uses AVX-512 on this machine and which kernels the
/// default f32 and u8 x i8 executors pick. Run with `--ignored --nocapture`,
/// with and without `RTEN_DISABLE_AVX512=1`.
#[cfg(target_arch = "x86_64")]
#[test]
#[ignore]
fn probe_isa_and_kernels() {
    println!("is_avx512_supported: {}", rten_simd::is_avx512_supported());
    println!(
        "f32 kernel: {}",
        GemmExecutor::<f32>::default().kernel_name()
    );
    println!(
        "u8i8i32 kernel: {}",
        GemmExecutor::<u8, i8, i32>::default().kernel_name()
    );
}
