import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Equal-weight, three-shell regression at one supported anchor, in exact arithmetic.
`q` denotes the shell mean of the squared distance, not the square of the mean distance.
The three ordinates are already averaged over supported visit blocks as in `fit_shells`. -/
noncomputable section

namespace Revisit.Shells

open scoped BigOperators

private def mean3 (a b c : ℝ) : ℝ := (a + b + c) / 3

def spread (q₁ q₂ q₃ : ℝ) : ℝ :=
  let m := mean3 q₁ q₂ q₃
  (q₁ - m)^2 + (q₂ - m)^2 + (q₃ - m)^2

/-- Intercept of the OLS fit used by `fit_shells` with `power=2, width=3`. -/
def intercept (q₁ q₂ q₃ y₁ y₂ y₃ : ℝ) : ℝ :=
  let m := mean3 q₁ q₂ q₃
  let slope := ((q₁ - m)*y₁ + (q₂ - m)*y₂ + (q₃ - m)*y₃) / spread q₁ q₂ q₃
  mean3 y₁ y₂ y₃ - m*slope

/-- Any nondegenerate triple recovers a curve exactly affine in squared distance. -/
theorem affine_exact (q₁ q₂ q₃ a b : ℝ) (h : spread q₁ q₂ q₃ ≠ 0) :
    intercept q₁ q₂ q₃ (a + b*q₁) (a + b*q₂) (a + b*q₃) = a := by
  unfold intercept
  dsimp only
  field_simp [h]
  unfold spread mean3
  ring

/-- Coefficient of the shell at squared distance `q` in the fitted intercept. -/
def shellWeight (q₁ q₂ q₃ q : ℝ) : ℝ :=
  let m := mean3 q₁ q₂ q₃
  1/3 - m*(q - m)/spread q₁ q₂ q₃

theorem weighted_form (q₁ q₂ q₃ y₁ y₂ y₃ : ℝ) :
    intercept q₁ q₂ q₃ y₁ y₂ y₃ =
      shellWeight q₁ q₂ q₃ q₁ * y₁ + shellWeight q₁ q₂ q₃ q₂ * y₂ +
      shellWeight q₁ q₂ q₃ q₃ * y₃ := by
  unfold intercept shellWeight mean3
  dsimp only
  ring

/-- For the actual, possibly irregular shell locations: convert bounds on the
three ordinate errors relative to `a+b*q` into a bound on the noise intercept. -/
theorem irregular_error_bound {q₁ q₂ q₃ y₁ y₂ y₃ a b δ₁ δ₂ δ₃ : ℝ}
    (hs : spread q₁ q₂ q₃ ≠ 0)
    (h₁ : |y₁ - (a+b*q₁)| ≤ δ₁) (h₂ : |y₂ - (a+b*q₂)| ≤ δ₂)
    (h₃ : |y₃ - (a+b*q₃)| ≤ δ₃) :
    |intercept q₁ q₂ q₃ y₁ y₂ y₃ - a| ≤
      |shellWeight q₁ q₂ q₃ q₁| * δ₁ + |shellWeight q₁ q₂ q₃ q₂| * δ₂ +
      |shellWeight q₁ q₂ q₃ q₃| * δ₃ := by
  let w := shellWeight q₁ q₂ q₃
  let e₁ := w q₁*(y₁ - (a+b*q₁))
  let e₂ := w q₂*(y₂ - (a+b*q₂))
  let e₃ := w q₃*(y₃ - (a+b*q₃))
  have he : intercept q₁ q₂ q₃ y₁ y₂ y₃ - a = e₁ + e₂ + e₃ := by
    calc
      _ = intercept q₁ q₂ q₃ y₁ y₂ y₃ -
          intercept q₁ q₂ q₃ (a+b*q₁) (a+b*q₂) (a+b*q₃) := by rw [affine_exact _ _ _ _ _ hs]
      _ = _ := by simp only [weighted_form, e₁, e₂, e₃, w]; ring
  have bound (u v d : ℝ) (h : |v| ≤ d) : |u*v| ≤ |u| * d := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left h (abs_nonneg u)
  rw [he]
  calc
    _ ≤ |e₁ + e₂| + |e₃| := abs_add_le _ _
    _ ≤ |e₁| + |e₂| + |e₃| := add_le_add_right (abs_add_le _ _) _
    _ ≤ _ := add_le_add (add_le_add (bound _ _ _ h₁) (bound _ _ _ h₂)) (bound _ _ _ h₃)

/-- Squared distances in ratio 1:2:4 give signed intercept weights 1, 1/2, −1/2. -/
theorem geometric_weights {q : ℝ} (hq : 0 < q) (y₁ y₂ y₃ : ℝ) :
    intercept q (2*q) (4*q) y₁ y₂ y₃ = y₁ + y₂/2 - y₃/2 := by
  have h : spread q (2*q) (4*q) = 14/3*q^2 := by unfold spread mean3; ring
  unfold intercept
  dsimp only
  rw [h]
  unfold mean3
  field_simp [ne_of_gt hq]
  ring

/-- At these radii, a second-order departure bounded by `M*s²` and an absolute
shell error bounded by `η` imply the displayed finite-scale intercept error. -/
theorem geometric_error_bound {q a b M η y₁ y₂ y₃ : ℝ} (hq : 0 < q)
    (h₁ : |y₁ - (a + b*q)| ≤ M*q^2 + η)
    (h₂ : |y₂ - (a + b*(2*q))| ≤ M*(2*q)^2 + η)
    (h₃ : |y₃ - (a + b*(4*q))| ≤ M*(4*q)^2 + η) :
    |intercept q (2*q) (4*q) y₁ y₂ y₃ - a| ≤ 11*M*q^2 + 2*η := by
  rw [geometric_weights hq]
  obtain ⟨l₁, u₁⟩ := abs_le.mp h₁
  obtain ⟨l₂, u₂⟩ := abs_le.mp h₂
  obtain ⟨l₃, u₃⟩ := abs_le.mp h₃
  apply abs_le.mpr
  constructor <;> linarith only [l₁, u₁, l₂, u₂, l₃, u₃]

/-- A right-hand limit suffices at radii in this fixed ratio. This says nothing
about whether a time-series sampling scheme supplies such accurate ordinates. -/
theorem geometric_limit {γ : ℝ → ℝ} {a : ℝ}
    (hγ : ∀ ε > (0:ℝ), ∃ d > (0:ℝ), ∀ s : ℝ, 0 < s → s < d → |γ s - a| < ε) :
    ∀ ε > (0:ℝ), ∃ d > (0:ℝ), ∀ q : ℝ, 0 < q → q < d →
      |intercept q (2*q) (4*q) (γ q) (γ (2*q)) (γ (4*q)) - a| < ε := by
  intro ε hε
  obtain ⟨d, hd, hs⟩ := hγ (ε/2) (by linarith)
  refine ⟨d/4, by linarith, ?_⟩
  intro q hq hqd
  obtain ⟨l₁, u₁⟩ := abs_lt.mp (hs q hq (by linarith))
  obtain ⟨l₂, u₂⟩ := abs_lt.mp (hs (2*q) (by linarith) (by linarith))
  obtain ⟨l₃, u₃⟩ := abs_lt.mp (hs (4*q) (by linarith) (by linarith))
  rw [geometric_weights hq]
  apply abs_lt.mpr
  constructor <;> linarith only [l₁, u₁, l₂, u₂, l₃, u₃]

/-- Conversion to the R² units used by the indicator, with the same variance on both sides. -/
theorem r2_error {aHat a E V : ℝ} (hV : 0 < V) (herr : |aHat - a| ≤ E) :
    |(1 - aHat/V) - (1 - a/V)| ≤ E/V := by
  have heq : (1 - aHat/V) - (1 - a/V) = -(aHat - a)/V := by ring
  rw [heq, abs_div, abs_neg, abs_of_pos hV]
  exact div_le_div_of_nonneg_right herr hV.le

/-- An upper bound for the oracle R² over a finite state law. Supported states
contribute a certified lower bound on their noise; others contribute zero. Use
weights for the entire target law, without renormalizing on supported states. -/
theorem supported_r2_certificate {ι : Type*} [Fintype ι] (supported : ι → Prop)
    [DecidablePred supported] (w noise estimate err : ι → ℝ) (hw : ∀ i, 0 ≤ w i)
    (hn : ∀ i, 0 ≤ noise i) (he : ∀ i, supported i → |estimate i - noise i| ≤ err i)
    {V : ℝ} (hV : 0 < V) :
    1 - (∑ i, w i * noise i)/V ≤
    1 - (∑ i, w i * (if supported i then max 0 (estimate i - err i) else 0))/V := by
  apply sub_le_sub_left
  apply (div_le_div_iff_of_pos_right hV).mpr
  apply Finset.sum_le_sum
  intro i _
  apply mul_le_mul_of_nonneg_left _ (hw i)
  by_cases hi : supported i
  · rw [if_pos hi]
    apply max_le (hn i)
    linarith only [(abs_le.mp (he i hi)).2]
  · simpa only [if_neg hi] using hn i

/-- Exact scalar half-squared increment of a deterministic field relative to the anchor 0. -/
def halfIncrement (f : ℝ → ℝ) (x : ℝ) : ℝ := (f x - f 0)^2 / 2

theorem quadratic_halfIncrement (x : ℝ) :
    halfIncrement (fun t => t^2) x = (x^2)^2 / 2 := by unfold halfIncrement; ring

theorem cubic_halfIncrement (x : ℝ) :
    halfIncrement (fun t => t*(3-t^2)) x = x^2*(3-x^2)^2 / 2 := by unfold halfIncrement; ring

/-- Both smooth deterministic fields have zero conditional noise. At positive squared
radii 1, 2, 4 their exact shell ordinates give intercepts on opposite sides of zero. -/
theorem smooth_counterexamples :
    (let γ := fun q : ℝ => q^2 / 2
     intercept 1 2 4 (γ 1) (γ 2) (γ 4) = -(5/2 : ℝ)) ∧
    (let γ := fun q : ℝ => q*(3-q)^2 / 2
     intercept 1 2 4 (γ 1) (γ 2) (γ 4) = (3/2 : ℝ)) := by
  norm_num [intercept, spread, mean3]

end Revisit.Shells
