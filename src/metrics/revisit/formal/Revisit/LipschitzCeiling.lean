import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Finite-sample deterministic upper certificates for any Euclidean Lipschitz formula.
Vertices are observations, edges are arbitrary selected pairs, and coordinates are finite.
The edge directions and multipliers may depend on the observed responses.
Distances and squared norms use one common coordinate system. -/
noncomputable section
open scoped BigOperators
namespace Revisit.LipschitzCeiling

variable {V E K : Type*} [Fintype V] [Fintype E] [Fintype K]

def dot (a b : K → ℝ) : ℝ := ∑ k, a k * b k

def normSq (a : K → ℝ) : ℝ := ∑ k, a k ^ 2

def diff (a b : K → ℝ) (k : K) : ℝ := a k - b k

def sse (y f : V → K → ℝ) : ℝ := ∑ i, normSq (diff (y i) (f i))

def edgeWork (l r : E → V) (z : E → K → ℝ) (y : V → K → ℝ) : ℝ :=
  ∑ e, dot (z e) (diff (y (l e)) (y (r e)))

/-- Signed sum of incident edge vectors at one vertex. -/
def load [DecidableEq V] (l r : E → V) (z : E → K → ℝ) (i : V) (k : K) : ℝ :=
  ∑ e, ((if l e = i then z e k else 0) - (if r e = i then z e k else 0))

def certificate [DecidableEq V] (l r : E → V) (z : E → K → ℝ)
    (y : V → K → ℝ) (cap : E → ℝ) : ℝ :=
  2 * (edgeWork l r z y - ∑ e, cap e) - ∑ i, normSq (load l r z i)

private theorem scalar_incidence [DecidableEq V] (l r : E → V) (a : E → ℝ) (v : V → ℝ) :
    (∑ i, (∑ e, ((if l e = i then a e else 0) - (if r e = i then a e else 0))) * v i) =
      ∑ e, a e * (v (l e) - v (r e)) := by
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro e _
  simp [sub_mul, Finset.sum_sub_distrib, ite_mul, mul_sub]

theorem incidence_identity [DecidableEq V] (l r : E → V) (z : E → K → ℝ) (y : V → K → ℝ) :
    (∑ i, dot (load l r z i) (y i)) = edgeWork l r z y := by
  unfold dot load edgeWork
  rw [Finset.sum_comm]
  calc
    _ = ∑ k, ∑ e, z e k * (y (l e) k - y (r e) k) := by
      apply Finset.sum_congr rfl
      intro k _
      exact scalar_incidence l r (fun e => z e k) (fun i => y i k)
    _ = _ := Finset.sum_comm

private theorem pairing_bound (a y f : K → ℝ) :
    2 * (dot a y - dot a f) - normSq a ≤ normSq (diff y f) := by
  unfold dot normSq diff
  rw [← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_le_sum
  intro k _
  nlinarith only [sq_nonneg (y k - f k - a k)]

/-- A completely general support bound; no optimality of the dual variables is required. -/
theorem weak_duality [DecidableEq V] (l r : E → V) (z : E → K → ℝ)
    (y f : V → K → ℝ) (cap : E → ℝ)
    (hf : ∀ e, dot (z e) (diff (f (l e)) (f (r e))) ≤ cap e) :
    certificate l r z y cap ≤ sse y f := by
  have work : edgeWork l r z f ≤ ∑ e, cap e := Finset.sum_le_sum (fun e _ => hf e)
  unfold certificate
  calc
    _ ≤ 2 * (edgeWork l r z y - edgeWork l r z f) - ∑ i, normSq (load l r z i) := by linarith
    _ ≤ _ := by
      rw [← incidence_identity, ← incidence_identity, ← Finset.sum_sub_distrib,
        Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_le_sum (fun i _ => pairing_bound (load l r z i) (y i) (f i))

private theorem node_gap (a y f : K → ℝ) :
    normSq (diff y f) - (2 * (dot a y - dot a f) - normSq a) =
      normSq (diff (diff y f) a) := by
  unfold normSq dot diff
  rw [← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_sub_distrib,
    ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro k _
  ring

/-- Exact primal-dual gap: residual/load mismatch plus edge support slack.
Equality gives a sufficient finite certificate of sharpness when f is feasible. -/
theorem gap_identity [DecidableEq V] (l r : E → V) (z : E → K → ℝ)
    (y f : V → K → ℝ) (cap : E → ℝ) :
    sse y f - certificate l r z y cap =
      (∑ i, normSq (diff (diff (y i) (f i)) (load l r z i))) +
      2 * ((∑ e, cap e) - edgeWork l r z f) := by
  have h := Finset.sum_congr (s₁ := Finset.univ) rfl
    (fun i _ => node_gap (load l r z i) (y i) (f i))
  simp only [Finset.sum_sub_distrib, ← Finset.mul_sum, incidence_identity] at h
  unfold sse certificate
  linarith

theorem sharp_when_balanced [DecidableEq V] (l r : E → V) (z : E → K → ℝ)
    (y f : V → K → ℝ) (cap : E → ℝ)
    (hres : ∀ i k, y i k - f i k = load l r z i k)
    (htight : edgeWork l r z f = ∑ e, cap e) :
    certificate l r z y cap = sse y f := by
  have h := gap_identity l r z y f cap
  simp [normSq, diff, hres, htight] at h
  linarith

/-- Euclidean support inequality without taking a square root, including zero radius. -/
theorem unit_pairing_bound (u v : K → ℝ) {R : ℝ} (hR : 0 ≤ R)
    (hu : normSq u ≤ 1) (hv : normSq v ≤ R^2) : dot u v ≤ R := by
  let t := dot u v
  have proj : 0 ≤ normSq v - (2*t)*dot u v + t^2*normSq u := by
    unfold normSq dot
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_nonneg (fun k _ => by nlinarith only [sq_nonneg (v k - t*u k)])
  change 0 ≤ normSq v - (2*t)*t + t^2*normSq u at proj
  have small := mul_le_mul_of_nonneg_left hu (sq_nonneg t)
  change t ≤ R
  nlinarith only [proj, small, hv, hR, sq_nonneg (t-R)]

/-- Specialization to a nonnegative edge multiplier times a direction of norm at most one.
A global Lipschitz bound implies the stated edgewise constraint with R(e)=L*d(e). -/
theorem lipschitz_sse_lower [DecidableEq V] (l r : E → V)
    (u : E → K → ℝ) (lam rad : E → ℝ) (y f : V → K → ℝ)
    (hu : ∀ e, normSq (u e) ≤ 1) (hl : ∀ e, 0 ≤ lam e) (hr : ∀ e, 0 ≤ rad e)
    (hf : ∀ e, normSq (diff (f (l e)) (f (r e))) ≤ (rad e)^2) :
    certificate l r (fun e k => lam e * u e k) y (fun e => lam e * rad e) ≤ sse y f := by
  apply weak_duality
  intro e
  have h := unit_pairing_bound (u e) (diff (f (l e)) (f (r e))) (hr e) (hu e) (hf e)
  calc
    _ = lam e * dot (u e) (diff (f (l e)) (f (r e))) := by simp only [dot, Finset.mul_sum, mul_assoc]
    _ ≤ _ := mul_le_mul_of_nonneg_left h (hl e)

/-- The positive common denominator is the centered sample total sum of squares in R² units. -/
theorem ceiling_of_sse_lower {D sseValue sst : ℝ} (hs : 0 < sst) (hc : D ≤ sseValue) :
    1 - sseValue/sst ≤ 1 - D/sst := by
  exact sub_le_sub_left (div_le_div_of_nonneg_right hc hs.le) _

/-- Increasing the Lipschitz budget weakens a fixed dual certificate. -/
theorem antitone_in_budget [DecidableEq V] (l r : E → V) (z : E → K → ℝ)
    (y : V → K → ℝ) (lam dist : E → ℝ) (hl : ∀ e, 0 ≤ lam e) (hd : ∀ e, 0 ≤ dist e)
    {L₁ L₂ : ℝ} (h : L₁ ≤ L₂) :
    certificate l r z y (fun e => lam e * (L₂ * dist e)) ≤
      certificate l r z y (fun e => lam e * (L₁ * dist e)) := by
  have sums := Finset.sum_le_sum (s := Finset.univ) (fun e _ =>
    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h (hd e)) (hl e))
  unfold certificate
  linarith

/-- For fixed, pairwise separated input vectors every denominator is a nonzero
constant. The expression is polynomial in the query coordinates: finite sums
and products of squared Euclidean distances. -/
def interpolant {P : Type*} [Fintype P] [DecidableEq V]
    (x : V → P → ℝ) (y : V → K → ℝ) (q : P → ℝ) (k : K) : ℝ :=
  ∑ i, y i k * ∏ j ∈ Finset.univ.erase i, normSq (diff q (x j)) / normSq (diff (x i) (x j))

omit [Fintype K] in
/-- All labels at any finite set of separated inputs are attained simultaneously
by the displayed interpolating expression, without a derivative or complexity budget. -/
theorem interpolant_fits {P : Type*} [Fintype P] [DecidableEq V]
    (x : V → P → ℝ) (y : V → K → ℝ)
    (hsep : ∀ i j, i ≠ j → normSq (diff (x i) (x j)) ≠ 0)
    (t : V) (k : K) : interpolant x y (x t) k = y t k := by
  unfold interpolant
  rw [Finset.sum_eq_single t]
  · have hp : (∏ j ∈ Finset.univ.erase t, normSq (diff (x t) (x j)) /
          normSq (diff (x t) (x j))) = 1 := by
      apply Finset.prod_eq_one
      intro j hj
      exact div_self (hsep t j (Finset.ne_of_mem_erase hj).symm)
    rw [hp, mul_one]
  · intro i _ hit
    have hp : (∏ j ∈ Finset.univ.erase i, normSq (diff (x t) (x j)) /
          normSq (diff (x i) (x j))) = 0 := by
      apply Finset.prod_eq_zero (Finset.mem_erase.mpr ⟨hit.symm, Finset.mem_univ t⟩)
      simp [normSq, diff]
    rw [hp, mul_zero]
  · intro ht
    exact (ht (Finset.mem_univ _)).elim

end Revisit.LipschitzCeiling
