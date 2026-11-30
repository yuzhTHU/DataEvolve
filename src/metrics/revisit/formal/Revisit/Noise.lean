import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring

/-!
# What a zero-distance independent revisit measures

`p i` is the probability of response `y i` conditional on one fixed state.
Two independent draws have product weights, also when the two states differ.
The algebraic identities require normalized weights; probabilistic uses assume
nonnegative weights as well. The last theorem pools squared errors over states
and, optionally, any finite number of response coordinates. There is no model
class restriction on the predictor `f`.
-/

noncomputable section

open scoped BigOperators

namespace Revisit.Noise

variable {I J X K : Type*} [Fintype I] [Fintype J] [Fintype X] [Fintype K]

/-- A finite weighted mean. -/
def mean (p y : I → ℝ) : ℝ := ∑ i, p i * y i

/-- Expected squared prediction error at a fixed state. -/
def risk (p y : I → ℝ) (a : ℝ) : ℝ := ∑ i, p i * (y i - a) ^ 2

/-- The conditional variance at that state. -/
def variance (p y : I → ℝ) : ℝ := risk p y (mean p y)

private theorem risk_moments {p : I → ℝ} (hp : ∑ i, p i = 1) (y : I → ℝ) (a : ℝ) :
    risk p y a = (∑ i, p i * y i ^ 2) - (2*a) * mean p y + a^2 := by
  calc
    _ = ∑ i, ((p i * y i ^ 2 - (2*a) * (p i * y i)) + a^2 * p i) := by
      unfold risk
      exact Finset.sum_congr rfl (fun i _ => by ring)
    _ = _ := by
      simp only [mean, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
        hp, mul_one]

/-- Replacing the best constant at this state by `a` incurs exactly its squared bias. -/
theorem risk_decomposition {p : I → ℝ} (hp : ∑ i, p i = 1) (y : I → ℝ) (a : ℝ) :
    risk p y a = variance p y + (a - mean p y)^2 := by
  unfold variance
  rw [risk_moments hp y a, risk_moments hp y (mean p y)]
  ring

/-- Two independent draws, with states allowed to be different. The nested sum
has pair weights `p i * q j`. Within-state time dependence need not factor this way. -/
def pairSemivariance (p y : I → ℝ) (q z : J → ℝ) : ℝ :=
  (∑ i, p i * risk q z (y i)) / 2

/-- Away from zero distance, an independent pair picks up the squared difference
of the two conditional means, in addition to the average conditional variance. -/
theorem pairSemivariance_eq {p : I → ℝ} {q : J → ℝ}
    (hp : ∑ i, p i = 1) (hq : ∑ j, q j = 1) (y : I → ℝ) (z : J → ℝ) :
    pairSemivariance p y q z = (variance p y + variance q z + (mean p y - mean q z)^2)/2 := by
  have expand : (∑ i, p i * risk q z (y i)) = variance q z + risk p y (mean q z) := by
    calc
      _ = ∑ i, (p i * variance q z + p i * (y i - mean q z)^2) := by
        apply Finset.sum_congr rfl
        intro i _
        rw [risk_decomposition hq z (y i), mul_add]
      _ = _ := by simp only [risk, Finset.sum_add_distrib, ← Finset.sum_mul, hp, one_mul]
  unfold pairSemivariance
  rw [expand, risk_decomposition hp y (mean q z)]
  ring

/-- At exactly the same state the independent-pair semivariance equals its noise variance. -/
theorem sameStateSemivariance {p : I → ℝ} (hp : ∑ i, p i = 1) (y : I → ℝ) :
    pairSemivariance p y p y = variance p y := by
  rw [pairSemivariance_eq hp hp]
  ring

/-- Under perfect dependence the second response repeats the first. With `variance > 0`,
this joint law has the same marginals as an independent revisit but strictly smaller semivariance. -/
theorem perfectlyDependentPair {p y : I → ℝ} (hv : 0 < variance p y) :
    (∑ i, p i * (y i - y i)^2)/2 < variance p y := by simpa using hv

private theorem mean_sub_const {p : I → ℝ} (hp : ∑ i, p i = 1) (y : I → ℝ) (c : ℝ) :
    mean p (fun i => y i - c) = mean p y - c := by
  simp only [mean, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp, one_mul]

/-- Subtracting any fixed trend value at this state leaves its conditional variance unchanged. -/
theorem variance_sub_const {p : I → ℝ} (hp : ∑ i, p i = 1) (y : I → ℝ) (c : ℝ) :
    variance p (fun i => y i - c) = variance p y := by
  unfold variance
  rw [mean_sub_const hp y c]
  unfold risk
  exact Finset.sum_congr rfl (fun i _ => by ring)

/-- At separated states only the residual *mean difference* contributes to the
finite-distance correction. The deterministic trend may take different values `a,b`. -/
theorem detrendedPairSemivariance {p : I → ℝ} {q : J → ℝ}
    (hp : ∑ i, p i = 1) (hq : ∑ j, q j = 1) (y : I → ℝ) (z : J → ℝ) (a b : ℝ) :
    pairSemivariance p (fun i => y i - a) q (fun j => z j - b) =
      (variance p y + variance q z + ((mean p y - a) - (mean q z - b))^2)/2 := by
  rw [pairSemivariance_eq hp hq, variance_sub_const hp y a, variance_sub_const hq z b,
    mean_sub_const hp y a, mean_sub_const hq z b]

/-- Local detrending lowers the *population* semivariance exactly when its trend
difference improves the squared approximation to the true conditional-mean difference. -/
theorem detrending_improves_iff {p : I → ℝ} {q : J → ℝ}
    (hp : ∑ i, p i = 1) (hq : ∑ j, q j = 1) (y : I → ℝ) (z : J → ℝ) (a b : ℝ) :
    pairSemivariance p (fun i => y i - a) q (fun j => z j - b) ≤ pairSemivariance p y q z ↔
      ((mean p y - mean q z) - (a - b))^2 ≤ (mean p y - mean q z)^2 := by
  have delta : (mean p y - a) - (mean q z - b) = (mean p y - mean q z) - (a - b) := by ring
  rw [detrendedPairSemivariance hp hq, pairSemivariance_eq hp hq, delta,
    div_le_div_iff_of_pos_right (zero_lt_two : (0 : ℝ) < 2), add_le_add_iff_left]

/-- Mean squared error pooled over states. -/
def modelRisk (w : X → ℝ) (p y : X → I → ℝ) (f : X → ℝ) : ℝ :=
  ∑ x, w x * risk (p x) (y x) (f x)

/-- A state-only predictor's excess risk is the weighted squared distance to the conditional mean. -/
theorem modelRisk_decomposition (w : X → ℝ) (p y : X → I → ℝ)
    (hp : ∀ x, ∑ i, p x i = 1) (f : X → ℝ) :
    modelRisk w p y f = modelRisk w p y (fun x => mean (p x) (y x)) +
      ∑ x, w x * (f x - mean (p x) (y x))^2 := by
  unfold modelRisk
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro x _
  change w x * risk (p x) (y x) (f x) = w x * variance (p x) (y x) + _
  rw [risk_decomposition (hp x) (y x) (f x), mul_add]

/-- Pooled population R² is maximized by the conditional-mean vector for any positive
common denominator `V`; in the application `V` is the sum of the coordinate variances.
The right-hand side is attained by choosing each coordinate of `f` equal to that mean. -/
theorem pooledR2_le_conditionalMean (w : X → ℝ) (hw : ∀ x, 0 ≤ w x)
    (p : X → I → ℝ) (hp : ∀ x, ∑ i, p x i = 1) (y : K → X → I → ℝ)
    (f : K → X → ℝ) {V : ℝ} (hV : 0 < V) :
    1 - (∑ k, modelRisk w p (y k) (f k)) / V ≤
      1 - (∑ k, modelRisk w p (y k) (fun x => mean (p x) (y k x))) / V := by
  apply sub_le_sub_left
  apply (div_le_div_iff_of_pos_right hV).mpr
  apply Finset.sum_le_sum
  intro k _
  rw [modelRisk_decomposition w p (y k) hp (f k)]
  exact le_add_of_nonneg_right (Finset.sum_nonneg (fun x _ => mul_nonneg (hw x) (sq_nonneg _)))

/-- Sum of the coordinate variances about their respective global means. With
normalized state weights, this is the population version of the pooled denominator. -/
def pooledVariance (w : X → ℝ) (p : X → I → ℝ) (y : K → X → I → ℝ) : ℝ :=
  ∑ k, modelRisk w p (y k) (fun _ => mean w (fun x => mean (p x) (y k x)))

/-- With a positive pooled variance the *population* oracle R² is in `[0,1]`.
The lower bound follows by comparing with the global-mean predictor, the upper
bound from nonnegative conditional noise. This does not constrain an extrapolated estimate. -/
theorem conditionalMeanR2_mem_unitInterval (w : X → ℝ) (hw : ∀ x, 0 ≤ w x)
    (p : X → I → ℝ) (hp : ∀ x, ∑ i, p x i = 1) (hp_nonneg : ∀ x i, 0 ≤ p x i)
    (y : K → X → I → ℝ) (hV : 0 < pooledVariance w p y) :
    let oracleR2 := 1 - (∑ k, modelRisk w p (y k) (fun x => mean (p x) (y k x))) /
      pooledVariance w p y
    0 ≤ oracleR2 ∧ oracleR2 ≤ 1 := by
  constructor
  · have h := pooledR2_le_conditionalMean w hw p hp y
        (fun k _ => mean w (fun x => mean (p x) (y k x))) hV
    change 1 - pooledVariance w p y / pooledVariance w p y ≤ _ at h
    rwa [div_self (ne_of_gt hV), sub_self] at h
  · apply sub_le_self
    apply div_nonneg _ hV.le
    unfold modelRisk risk
    apply Finset.sum_nonneg
    intro k _
    apply Finset.sum_nonneg
    intro x _
    apply mul_nonneg (hw x)
    apply Finset.sum_nonneg
    intro i _
    exact mul_nonneg (hp_nonneg x i) (sq_nonneg _)

end Revisit.Noise
