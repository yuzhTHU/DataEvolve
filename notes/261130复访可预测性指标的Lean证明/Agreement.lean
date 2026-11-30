import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Agreement of supported trend vectors at a fixed query state

The type `ι` indexes the periods that pass the geometric support check. In the
implementation it contains at most four elements. The type `κ` indexes output
coordinates, and `u i` is the prediction in period `i` minus the shared pilot
mean. Omitting an unsupported zero row gives the same sums as the NumPy code.

These are exact-real identities, conditional on the fitted vectors and their
support. The overall gate also multiplies the local agreement by a separately
estimated global weight.
-/
namespace Revisit.Agreement

open scoped BigOperators

noncomputable section

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- Sum of squared lengths of the supported vectors. -/
def energy (u : ι → κ → ℝ) : ℝ := ∑ c, ∑ i, u i c ^ 2

/-- The numerator computed as the squared length of the vector sum minus the energy. -/
def cross (u : ι → κ → ℝ) : ℝ := (∑ c, (∑ i, u i c) ^ 2) - energy u

/-- Sum of squared distances over **ordered** pairs of supported periods. -/
def disagreement (u : ι → κ → ℝ) : ℝ := ∑ c, ∑ i, ∑ j, (u i c - u j c) ^ 2

/-- Denominator of the untruncated ratio. -/
def denominator (u : ι → κ → ℝ) : ℝ := ((Fintype.card ι : ℝ) - 1) * energy u

/-- Local agreement before multiplying by the across-period global skill. -/
def score (u : ι → κ → ℝ) : ℝ :=
  if 3 ≤ Fintype.card ι ∧ 0 < energy u then
    max 0 (min 1 (cross u / denominator u))
  else 0

private theorem scalar_disagreement (v : ι → ℝ) :
    ∑ i, ∑ j, (v i - v j) ^ 2 =
      2 * ((Fintype.card ι : ℝ) * (∑ i, v i ^ 2) - (∑ i, v i) ^ 2) := by
  calc
    _ = ∑ i, ∑ j, (v i ^ 2 - 2 * (v i * v j) + v j ^ 2) := by
      apply Finset.sum_congr rfl; intro i _
      apply Finset.sum_congr rfl; intro j _; ring
    _ = _ := by
      simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_const,
        Finset.card_univ, nsmul_eq_mul, ← Finset.mul_sum, ← Finset.sum_mul]
      ring

/-- The shortfall from a perfect numerator is exactly half the ordered-pair disagreement. -/
theorem disagreement_identity (u : ι → κ → ℝ) :
    disagreement u = 2 * (denominator u - cross u) := by
  calc
    disagreement u = ∑ c, 2 * ((Fintype.card ι : ℝ) * (∑ i, u i c ^ 2) - (∑ i, u i c) ^ 2) := by
      apply Finset.sum_congr rfl
      intro c _
      exact scalar_disagreement (fun i => u i c)
    _ = 2 * (denominator u - cross u) := by
      unfold denominator cross energy
      simp only [← Finset.mul_sum, Finset.sum_sub_distrib]
      ring

theorem disagreement_nonneg (u : ι → κ → ℝ) : 0 ≤ disagreement u := by
  unfold disagreement
  positivity

theorem disagreement_eq_zero_iff (u : ι → κ → ℝ) :
    disagreement u = 0 ↔ ∀ i j, u i = u j := by
  constructor
  · intro h i j
    unfold disagreement at h
    funext c
    have hc := (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => by positivity)).mp h c (Finset.mem_univ _)
    have hi := (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => by positivity)).mp hc i (Finset.mem_univ _)
    have hj := (Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => by positivity)).mp hi j (Finset.mem_univ _)
    apply sub_eq_zero.mp
    simpa using hj
  · intro h
    have e (i j : ι) (c : κ) : u i c - u j c = 0 := sub_eq_zero.mpr (congrFun (h i j) c)
    simp [disagreement, e]

/-- Insufficient period support sets the score to zero even if the vectors agree. -/
theorem score_of_insufficient_support (u : ι → κ → ℝ) (h : Fintype.card ι < 3) :
    score u = 0 := by simp [score, not_le_of_gt h]

theorem score_of_zero_energy (u : ι → κ → ℝ) (h : energy u = 0) :
    score u = 0 := by simp [score, h]

private theorem denominator_pos (u : ι → κ → ℝ) (hs : 3 ≤ Fintype.card ι)
    (he : 0 < energy u) : 0 < denominator u := by
  have hc : (3 : ℝ) ≤ (Fintype.card ι : ℝ) := by exact_mod_cast hs
  exact mul_pos (by linarith) he

/-- With positive energy and support, disagreement determines the entire local score. -/
theorem score_eq_disagreement (u : ι → κ → ℝ) (hs : 3 ≤ Fintype.card ι) (he : 0 < energy u) :
    score u = max 0 (1 - disagreement u / (2 * denominator u)) := by
  have hd := denominator_pos u hs he
  have hD := disagreement_identity u
  have hC : cross u ≤ denominator u := by linarith [disagreement_nonneg u]
  have hr : cross u / denominator u ≤ 1 := (div_le_one hd).mpr hC
  rw [score, if_pos ⟨hs, he⟩, min_eq_right hr]
  congr 1
  apply (div_eq_iff hd.ne').mpr
  have hden : 2 * denominator u ≠ 0 := by positivity
  have hcancel := div_mul_cancel₀ (disagreement u) hden
  nlinarith only [hD, hcancel]

/-- A positive agreement threshold imposes an exact bound on the relative pairwise disagreement. -/
theorem threshold_iff (u : ι → κ → ℝ) (hs : 3 ≤ Fintype.card ι) (he : 0 < energy u)
    (t : ℝ) (ht : 0 < t) :
    t ≤ score u ↔ disagreement u ≤ (1 - t) * (2 * denominator u) := by
  rw [score_eq_disagreement u hs he, le_max_iff]
  simp only [not_le.mpr ht, false_or]
  have hd := denominator_pos u hs he
  have h2 : 0 < 2 * denominator u := by positivity
  constructor
  · intro h
    apply (div_le_iff₀ h2).mp
    linarith
  · intro h
    have hq := (div_le_iff₀ h2).mpr h
    linarith

/-- Full agreement requires exactly identical supported vectors, including their magnitudes. -/
theorem score_eq_one_iff (u : ι → κ → ℝ) (hs : 3 ≤ Fintype.card ι) (he : 0 < energy u) :
    score u = 1 ↔ ∀ i j, u i = u j := by
  rw [score_eq_disagreement u hs he, ← disagreement_eq_zero_iff]
  have hd := denominator_pos u hs he
  constructor
  · intro h
    by_cases hp : 0 ≤ 1 - disagreement u / (2 * denominator u)
    · rw [max_eq_right hp] at h
      have hq : disagreement u / (2 * denominator u) = 0 := by linarith
      exact (div_eq_zero_iff.mp hq).resolve_right (by positivity)
    · rw [max_eq_left (le_of_not_ge hp)] at h
      norm_num at h
  · intro h
    simp [h]

/-- Unconditional maximum criterion, including the support and zero-energy guards. -/
theorem perfect_score_iff (u : ι → κ → ℝ) :
    score u = 1 ↔ 3 ≤ Fintype.card ι ∧ 0 < energy u ∧ ∀ i j, u i = u j := by
  by_cases h : 3 ≤ Fintype.card ι ∧ 0 < energy u
  · simp [h.1, h.2, score_eq_one_iff u h.1 h.2]
  · constructor
    · intro hs
      simp [score, h] at hs
    · rintro ⟨hs, he, _⟩
      exact (h ⟨hs, he⟩).elim

/-- At two distinct query states, four perfectly reproducible but inaccurate centered
predictions can increase the observed pair semivariance after detrending. The
respective trends to subtract are explicitly the common predictions at those states.
This example fixes the fitted fields; it makes no claim about which data produced them. -/
theorem perfect_agreement_can_increase_semivariance (scale : ℝ) (hscale : 0 < scale) :
    let a : Fin 4 → Fin 1 → ℝ := fun _ _ => 1
    let b : Fin 4 → Fin 1 → ℝ := fun _ _ => 2
    let semi := fun (x y : ℝ) => (x - y) ^ 2 / 2
    let left := 0 - scale * a 0 0
    let right := 0 - scale * b 0 0
    score a = 1 ∧ score b = 1 ∧ semi left right = scale ^ 2 / 2 ∧
      semi 0 0 < semi left right := by
  dsimp only
  refine ⟨(perfect_score_iff _).2 ⟨by decide, ?_, fun _ _ => rfl⟩,
    (perfect_score_iff _).2 ⟨by decide, ?_, fun _ _ => rfl⟩, ?_, ?_⟩
  · norm_num [energy]
  · norm_num [energy]
  · ring
  · nlinarith only [sq_pos_of_pos hscale]

end

end Revisit.Agreement
