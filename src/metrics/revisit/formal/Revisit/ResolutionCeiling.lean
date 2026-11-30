import Revisit.Noise
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# What a reproducible spatial resolution can explain

Within one coarse cell, `w` is the law of the exact state and `p x` the
conditional law of the response given state `x`. The proofs use finite laws.
For multiple cells or coordinates, the squared errors add before normalization.
The multiscale theorems use population scores. Their sampling bounds are
explicit hypotheses, as is the behavior below the finest supported scale.
-/

noncomputable section
open scoped BigOperators
namespace Revisit.ResolutionCeiling
open Revisit.Noise

variable {X I : Type*} [Fintype X] [Fintype I]

/-- Exact-state Bayes risk within a cell. -/
def fineRisk (w : X → ℝ) (p y : X → I → ℝ) : ℝ :=
  modelRisk w p y (fun x => mean (p x) (y x))

/-- The part of the conditional mean that varies inside the cell. -/
def hiddenEnergy (w : X → ℝ) (p y : X → I → ℝ) : ℝ :=
  variance w (fun x => mean (p x) (y x))

/-- Three contributions to prediction error: true noise, unresolved variation of
the exact-state conditional mean, and error in predicting the cell mean. -/
theorem cell_risk_decomposition {w : X → ℝ} (hw : ∑ x, w x = 1)
    {p : X → I → ℝ} (hp : ∀ x, ∑ i, p x i = 1) (y : X → I → ℝ) (a : ℝ) :
    modelRisk w p y (fun _ => a) = fineRisk w p y + hiddenEnergy w p y +
      (a - mean w (fun x => mean (p x) (y x)))^2 := by
  rw [modelRisk_decomposition w p y hp (fun _ => a)]
  let m := fun x => mean (p x) (y x)
  have he : (∑ x, w x * (a - m x)^2) = risk w m a := by
    exact Finset.sum_congr rfl (fun x _ => by ring)
  change fineRisk w p y + (∑ x, w x * (a - m x)^2) = _
  rw [he, risk_decomposition hw]
  change _ = fineRisk w p y + variance w m + (a - mean w m)^2
  ring

/-- Among all predictions that see only the cell, the cell mean is optimal. -/
theorem cell_mean_is_optimal {w : X → ℝ} (hw : ∑ x, w x = 1)
    {p : X → I → ℝ} (hp : ∀ x, ∑ i, p x i = 1) (y : X → I → ℝ) (a : ℝ) :
    modelRisk w p y (fun _ => mean w (fun x => mean (p x) (y x))) ≤
      modelRisk w p y (fun _ => a) := by
  rw [cell_risk_decomposition hw hp y, cell_risk_decomposition hw hp y a]
  simp only [sub_self, zero_pow (by decide : 2 ≠ 0), add_zero]
  exact le_add_of_nonneg_right (sq_nonneg _)

/-- Aggregating across cells (or cell-coordinate pairs), the ceiling for the
exact input exceeds the cell-mean ceiling by precisely the unresolved variance / V. -/
theorem resolution_gap {C : Type*} [Fintype C] (mass : C → ℝ) (w : C → X → ℝ)
    (hw : ∀ c, ∑ x, w c x = 1) (p y : C → X → I → ℝ)
    (hp : ∀ c x, ∑ i, p c x i = 1) (V : ℝ) :
    (1 - (∑ c, mass c * fineRisk (w c) (p c) (y c))/V) =
      (1 - (∑ c, mass c * modelRisk (w c) (p c) (y c)
        (fun _ => mean (w c) (fun x => mean (p c x) (y c x))))/V) +
      (∑ c, mass c * hiddenEnergy (w c) (p c) (y c))/V := by
  simp_rw [cell_risk_decomposition (hw _) (hp _), sub_self, zero_pow (by decide : 2 ≠ 0),
    add_zero, mul_add, Finset.sum_add_distrib]
  ring

/-- A single unresolved balanced sign has coarse R² zero and exact-state R² one.
The two states may be embedded at arbitrarily close distinct real coordinates,
where a linear function suffices to recover the sign. -/
theorem hidden_sign_counterexample :
    let w := fun _ : Bool => (1/2 : ℝ)
    let p := fun (_ : Bool) (_ : Unit) => (1 : ℝ)
    let y := fun (x : Bool) (_ : Unit) => if x then (1 : ℝ) else -1
    (1 - modelRisk w p y (fun _ => 0) = 0) ∧ (1 - fineRisk w p y = 1) := by
  norm_num [fineRisk, modelRisk, risk, mean, Fintype.sum_bool]

/-- If future *population* refinement gains decay by at least a factor two at
every step, all remaining gains together are at most the last observed gain `d 0`.
`range n` sums the next `n` gains, excluding the observed `d 0`. -/
theorem future_gain_budget (d : ℕ → ℝ) (hd : ∀ n, 2*d (n+1) ≤ d n) (n : ℕ) :
    (∑ j ∈ Finset.range n, d (j+1)) + d n ≤ d 0 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ]
    linarith only [ih, hd n]

/-- Passing to the exact-state limit requires completeness of refinements, and
the decay law must continue at every unobserved scale. Neither follows from a
finite plateau. The approximation hypothesis is the one-sided form of convergence. -/
theorem full_ceiling_of_halving {full fine : ℝ} (d : ℕ → ℝ)
    (hn : ∀ n, 0 ≤ d n) (hd : ∀ n, 2*d (n+1) ≤ d n)
    (ha : ∀ ε : ℝ, 0 < ε → ∃ n : ℕ, full ≤ fine + (∑ j ∈ Finset.range n, d (j+1)) + ε) :
    full ≤ fine + d 0 := by
  by_contra! h
  obtain ⟨n, he⟩ := ha ((full-fine-d 0)/2) (by linarith)
  linarith only [future_gain_budget d hd n, hn n, he, h]

/-- Propagate upper bounds on the supported score and the last observed gain
when the unresolved gain is at most `κ` times that gain. These upper bounds must
hold jointly; this algebra does not certify a resampling coverage probability. -/
theorem full_ceiling_of_tail_budget {full fine gain κ upperFine upperGain : ℝ}
    (hk : 0 ≤ κ) (ht : full - fine ≤ κ*gain) (hf : fine ≤ upperFine)
    (hg : gain ≤ upperGain) : full ≤ upperFine + κ*upperGain := by
  linarith only [ht, hf, mul_le_mul_of_nonneg_left hg hk]

/-- Finite-design squared-error certificate for a candidate whose residual norm
inside fine cells (`u`) does not exceed its norm in the last resolved octave (`t`).
`a,b` are the response norms in those two orthogonal components. Orthogonality
and two reverse triangle inequalities give the `herr` hypothesis for any candidate.
No response noise model or randomness is needed. -/
theorem octave_formula_sse_bound {a b t u sse : ℝ} (hu : u ≤ t)
    (herr : (a-t)^2 + (b-u)^2 ≤ sse) : (max 0 (b-a))^2 / 2 ≤ sse := by
  by_cases h : a ≤ b
  · rw [max_eq_right (by linarith : 0 ≤ b-a)]
    have hs : (b-a)^2 ≤ ((b-u)-(a-t))^2 := by
      nlinarith only [mul_nonneg (show 0 ≤ ((b-u)-(a-t))-(b-a) by linarith)
        (show 0 ≤ ((b-u)-(a-t))+(b-a) by linarith)]
    nlinarith only [hs, sq_nonneg ((a-t)+(b-u)), herr]
  · rw [max_eq_left (by linarith : b-a ≤ 0)]
    nlinarith only [sq_nonneg (a-t), sq_nonneg (b-u), herr]

/-- For nonnegative `a ≤ b`, the norm-plane lower bound is attained at `t=u=(a+b)/2`.
Realizability in a particular class of formulas is a separate issue. -/
theorem octave_norm_bound_attained (a b : ℝ) :
    (a - (a+b)/2)^2 + (b - (a+b)/2)^2 = (b-a)^2 / 2 := by ring

end Revisit.ResolutionCeiling
