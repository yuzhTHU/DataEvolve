import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Revisit.Shrinkage

/-- Conditional or pooled squared loss when a common weight multiplies a proposal.
N = E[(Y-c)·(g-c)], D = E[‖g-c‖²], C = E[‖Y-c‖²]. -/
noncomputable def loss (C N D w : ℝ) : ℝ := C - 2*w*N + w^2*D

theorem gain_over_mean (C N D w : ℝ) :
    loss C N D 0 - loss C N D w = w*(2*N-w*D) := by unfold loss; ring

theorem gain_over_full (C N D w : ℝ) :
    loss C N D 1 - loss C N D w = (1-w)*((1+w)*D-2*N) := by unfold loss; ring

/-- A positive, partial correction beats both endpoints exactly in this interval. -/
theorem improves_both_iff (C N D w : ℝ) (hp : 0 < w) (hl : w < 1) :
    (loss C N D w < loss C N D 0 ∧ loss C N D w < loss C N D 1) ↔
      (w*D < 2*N ∧ 2*N < (1+w)*D) := by
  rw [← sub_pos, gain_over_mean, ← sub_pos (a := loss C N D 1) (b := loss C N D w), gain_over_full,
      mul_pos_iff_of_pos_left hp, mul_pos_iff_of_pos_left (sub_pos.mpr hl)]
  constructor <;> intro h <;> constructor <;> linarith [h.1, h.2]

/-- On the same weighted validation moments, any coefficient between zero and
the positive least-squares optimum is safe relative to the constant predictor. -/
theorem safe_validation_step (C N D w : ℝ) (hw : 0 ≤ w) (hD : 0 ≤ D) (h : w*D ≤ N) :
    loss C N D w ≤ loss C N D 0 := by
  have hN := le_trans (mul_nonneg hw hD) h
  apply sub_nonneg.mp
  rw [gain_over_mean]
  exact mul_nonneg hw (by linarith)

/-- Validation gain transfers to a target period up to discrepancies of its two
moments. For a state-dependent local gate, absorb that gate into the proposal
before computing each pair of moments; w is then a common multiplier. -/
theorem transfer_gain (Cv Ct Nv Nt Dv Dt w eN eD : ℝ)
    (hw : 0 ≤ w) (hn : Nv - eN ≤ Nt) (hd : Dt ≤ Dv + eD) :
    loss Cv Nv Dv 0 - loss Cv Nv Dv w - (2*w*eN + w^2*eD) ≤
      loss Ct Nt Dt 0 - loss Ct Nt Dt w := by
  rw [gain_over_mean, gain_over_mean]
  nlinarith only [mul_nonneg hw (sub_nonneg.mpr hn),
    mul_nonneg (sq_nonneg w) (sub_nonneg.mpr hd)]

theorem change_identity (w₁ w₂ d₁ d₂ : ℝ) :
    w₁*d₁-w₂*d₂ = w₁*(d₁-d₂)+(w₁-w₂)*d₂ := by ring

theorem sensitivity_bound (w₁ w₂ d₁ d₂ : ℝ) (hw : 0 ≤ w₁) :
    |w₁*d₁-w₂*d₂| ≤ w₁ * |d₁-d₂| + |w₁-w₂| * |d₂| := by
  rw [change_identity]
  calc _ ≤ _ := abs_add_le _ _
       _ = _ := by rw [abs_mul, abs_mul, abs_of_nonneg hw]

end Revisit.Shrinkage
