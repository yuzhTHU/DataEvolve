import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Archimedean
import Mathlib.Tactic.Linarith

/-! Lower bounds supplied by explicit formulas. Squared loss may be empirical
or population loss. The finite-family theorem transfers marginal error bounds to
the maximum reported endpoint on a finite probability space. It makes no
independence assumption and does not derive the marginal bounds. -/

noncomputable section
open scoped BigOperators
namespace Revisit.AchievableLower

/-- All candidate formulas are evaluated for the same target, loss and variance. -/
def bestScore {F : Type*} (formulas : Set F) (risk : F → ℝ) (variance : ℝ) : ℝ :=
  sSup ((fun f => 1 - risk f / variance) '' formulas)

theorem witness_le_best {F : Type*} {formulas : Set F} {risk : F → ℝ} {v : ℝ}
    (hv : 0 < v) (hn : ∀ f ∈ formulas, 0 ≤ risk f) {g : F} (hg : g ∈ formulas) :
    1 - risk g / v ≤ bestScore formulas risk v := by
  apply le_csSup _ (Set.mem_image_of_mem _ hg)
  refine ⟨1, ?_⟩
  rintro _ ⟨f, hf, rfl⟩
  exact sub_le_self _ (div_nonneg (hn f hf) hv.le)

/-- A lower endpoint for one witness transfers pointwise, even on an arbitrary
evaluation sample space. This applies in particular if the witness was frozen
before observing that sample. -/
theorem coverage_event_subset {Ω : Type*} (lower : Ω → ℝ) {witness oracle : ℝ}
    (h : witness ≤ oracle) :
    {ω | lower ω ≤ witness} ⊆ {ω | lower ω ≤ oracle} :=
  fun _ hω => le_trans hω h

/-- Total weight of evaluations where the proposed lower endpoint overshoots. -/
def missMass {Ω : Type*} [Fintype Ω] (w lower : Ω → ℝ) (truth : ℝ) : ℝ :=
  ∑ ω, if truth < lower ω then w ω else 0

private theorem missMass_mono_truth {Ω : Type*} [Fintype Ω] (w lower : Ω → ℝ)
    (hw : ∀ ω, 0 ≤ w ω) {s t : ℝ} (hst : s ≤ t) :
    missMass w lower t ≤ missMass w lower s := by
  apply Finset.sum_le_sum
  intro ω _
  by_cases ht : t < lower ω
  · simp [ht, lt_of_le_of_lt hst ht]
  · by_cases hs : s < lower ω <;> simp [ht, hs, hw ω]

private theorem missMass_max_le {Ω : Type*} [Fintype Ω] (w a b : Ω → ℝ)
    (hw : ∀ ω, 0 ≤ w ω) (t : ℝ) :
    missMass w (fun ω => max (a ω) (b ω)) t ≤ missMass w a t + missMass w b t := by
  unfold missMass
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro ω _
  by_cases ha : t < a ω <;> by_cases hb : t < b ω <;>
    simp [ha, hb, hw ω]

/-- If each of three predeclared witnesses has marginal error probability at
most alpha/3, their largest endpoint bounds the best score with error at most
alpha. For probabilities the weights have unit mass; the inequality holds for
nonnegative weights regardless of their sum. -/
theorem three_witness_miss_bound {Ω : Type*} [Fintype Ω] (w a b c : Ω → ℝ)
    (hw : ∀ ω, 0 ≤ w ω) {sa sb sc oracle alpha : ℝ}
    (hoa : sa ≤ oracle) (hob : sb ≤ oracle) (hoc : sc ≤ oracle)
    (ha : missMass w a sa ≤ alpha/3) (hb : missMass w b sb ≤ alpha/3)
    (hc : missMass w c sc ≤ alpha/3) :
    missMass w (fun ω => max (a ω) (max (b ω) (c ω))) oracle ≤ alpha := by
  calc
    _ ≤ missMass w a oracle + missMass w (fun ω => max (b ω) (c ω)) oracle :=
      missMass_max_le w a _ hw oracle
    _ ≤ missMass w a sa + (missMass w b sb + missMass w c sc) :=
      add_le_add (missMass_mono_truth w a hw hoa)
        ((missMass_max_le w b c hw oracle).trans
          (add_le_add (missMass_mono_truth w b hw hob) (missMass_mono_truth w c hw hoc)))
    _ ≤ alpha := by linarith

/-- For any predeclared finite, nonempty family, the mass where the largest
endpoint overshoots the oracle is at most the sum of the marginal budgets.
Taking budgets summing to alpha gives simultaneous coverage with normalized
weights, conditional on the individual bounds and without independence. -/
theorem finite_witness_miss_bound {Ω I : Type*} [Fintype Ω]
    (family : Finset I) (hne : family.Nonempty) (w : Ω → ℝ) (hw : ∀ ω, 0 ≤ w ω)
    (lower : I → Ω → ℝ) (score budget : I → ℝ) (oracle : ℝ)
    (hscore : ∀ i ∈ family, score i ≤ oracle)
    (hmarginal : ∀ i ∈ family, missMass w (lower i) (score i) ≤ budget i) :
    missMass w (fun ω => family.sup' hne (fun i => lower i ω)) oracle ≤
      ∑ i ∈ family, budget i := by
  classical
  calc
    _ ≤ ∑ ω, ∑ i ∈ family, (if oracle < lower i ω then w ω else 0) := by
      apply Finset.sum_le_sum
      intro ω _
      by_cases h : oracle < family.sup' hne (fun i => lower i ω)
      · obtain ⟨i, hi, hmiss⟩ := (Finset.lt_sup'_iff hne).mp h
        rw [if_pos h]
        calc
          w ω = (if oracle < lower i ω then w ω else 0) := (if_pos hmiss).symm
          _ ≤ _ := Finset.single_le_sum (f := fun j => if oracle < lower j ω then w ω else 0)
            (fun j _ => by by_cases hj : oracle < lower j ω <;> simp [hj, hw]) hi
      · rw [if_neg h]
        exact Finset.sum_nonneg (fun j _ => by split <;> simp [hw])
    _ = ∑ i ∈ family, missMass w (lower i) oracle := Finset.sum_comm
    _ ≤ _ := Finset.sum_le_sum fun i hi =>
      (missMass_mono_truth w (lower i) hw (hscore i hi)).trans (hmarginal i hi)

end Revisit.AchievableLower
